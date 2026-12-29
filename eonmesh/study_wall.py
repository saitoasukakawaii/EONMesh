"""Replay the measured cycle and compare wall fields between refinement levels."""

import json
from functools import lru_cache
from pathlib import Path

import meshio
import numpy as np

from . import fsi_study
from .bundle_io import _hash, _read
from .domains import interface_pairs, split
from .estimate import mark
from .fsi_estimate import _field
from .mesh_archive import publish, replay
from .mesh_study import DIRECTIONS
from .partition import _load
from .schema import WALL, is_outlet, keys, load_json, number
from .wall_difference import QUANTITIES, WallCycle, compare

RECEIPT = "wall-comparison.json"


def settings(options):
    keys(options, (), ("quantity", "theta", "max_pairs", "comparison"))
    cfg = dict(quantity="TAWSS_Pa", theta=0.5, max_pairs=2_000_000, comparison="adjacent")
    cfg.update(options)
    cfg["theta"] = number(cfg["theta"], "theta")
    if cfg["theta"] > 1 or cfg["quantity"] not in QUANTITIES:
        raise ValueError("invalid wall marking quantity or theta")
    if type(cfg["max_pairs"]) is not int or not 1 <= cfg["max_pairs"] <= 100_000_000:
        raise ValueError("invalid wall comparison pair limit")
    if cfg["comparison"] not in ("adjacent", "finest"):
        raise ValueError("wall comparison must be adjacent or finest")
    return cfg


def _relative_pressure(positions, pressure, outlets, ids):
    """Remove the moving outlet mean separately at each time and on each grid."""
    measures = np.linalg.norm(fsi_study._area(positions, outlets), axis=1)
    if not np.isfinite(measures).all() or (measures <= 0).any() or not len(measures):
        raise ValueError("invalid outlet measures")
    p = pressure.reshape(-1) - pressure.flat[outlets[0, 0]]
    mean = np.average(p[outlets].mean(axis=1), weights=measures)
    return (p[ids] - mean)[:, None]


def _wall(folder, receipt):
    """Read only the verified final period, in fluid wall node and face order."""
    mesh = _load(folder / "mesh")
    fluid, solid = split(*mesh[:5])
    i, j = (interface_pairs(fluid, solid) - 1).T
    shared = mesh[3].neighbors >= 0
    parents = np.column_stack((mesh[3].owners[shared], mesh[3].neighbors[shared]))
    wall = fluid.faces[fluid.tags == WALL]
    ids, inv = np.unique(wall, return_inverse=True)
    surface = _read(folder / "wall_cycle.vtu")
    if (
        not np.array_equal(i, ids)
        or not np.array_equal(fluid.global_ids[wall], mesh[3].faces[shared])
        or not np.array_equal(surface.points, fluid.points[i])
        or not np.array_equal(surface.cells[0].data, inv.reshape(-1, 3))
    ):
        raise ValueError("wall cycles and parent element identities differ")
    steps = load_json(folder / "cycle.json")
    outlets = fluid.faces[[is_outlet(int(tag)) for tag in fluid.tags]]
    pressure, displacement = [], []
    for sample in steps:
        k = sample["step"]
        body = _field(solid, folder / f"result_step{k}_solid.vtu", "displacement", 1.0e-10)
        fluid_row = _field(fluid, folder / f"result_step{k}.vtu", "mesh_displacement", 1.0e-10)
        displacement.append(body["displacement"][j])
        positions = fluid.points + fluid_row["mesh_displacement"]
        pressure.append(_relative_pressure(positions, fluid_row["pressure"], outlets, i))
    if receipt["sha256"] != fsi_study._files(folder):
        raise ValueError("solver output changed while reading wall history")
    data = surface.cell_data
    cycle = WallCycle(
        surface.points,
        surface.cells[0].data,
        data["TAWSS_Pa"][0],
        data["OSI"][0],
        data["OSI_defined"][0].astype(bool),
        np.array([row["time_s"] for row in steps]),
        np.asarray(displacement),
        np.asarray(pressure),
    )
    return cycle, parents, len(mesh[1])


def _indicator(fields, parents, count, coarse, fine, cfg):
    """Dörfler marking on whole coarse wall faces with both incident cells."""
    name = cfg["quantity"]
    if name == "OSI" and not (
        fields["coarse_OSI_defined"].all() and fields["fine_OSI_defined"].all()
    ):
        return None, dict(status="incomplete_osi_support")
    delta = fields[name + ("_delta" if name in ("TAWSS_Pa", "OSI") else "_rms")]
    attr = dict(
        TAWSS_Pa="tawss",
        OSI="osi",
        displacement_m="displacement",
        outlet_relative_pressure_Pa="pressure",
    )[name]
    peak = max(float(np.abs(getattr(cycle, attr)).max()) for cycle in (coarse, fine))
    amplitude = float(np.max(np.abs(delta)))
    if amplitude <= 128 * np.finfo(float).eps * peak:
        return None, dict(status="roundoff")
    score = np.bincount(
        fields["coarse_face"], fields["area_m2"] * (delta / amplitude) ** 2, minlength=len(parents)
    )
    if not np.isfinite(score).all():
        raise ValueError("nonfinite wall contributions")
    positive = np.flatnonzero(score)
    marked = positive[mark(score[positive], cfg["theta"])]
    if not len(marked):
        raise ValueError("unrepresentable wall discrepancy")
    selected = np.unique(parents[marked])
    error = np.zeros(count)
    error[selected] = 2.0
    fields["marked_coarse_face"] = np.isin(fields["coarse_face"], marked).astype(np.int32)
    return error, dict(
        status="marked",
        marked_faces=len(marked),
        marked_cells=len(selected),
        squared_difference_fraction=float(score[marked].sum() / score.sum()),
    )


def _target(axis, geometry, error, fields, parents):
    """Keep explicit prism layers intact and leave unmarked columns neutral."""
    if geometry["type"] == "tube":
        return "subdivide-tet", dict(error=error)
    if geometry["type"] == "surface" and "boundary_layer" in geometry:
        if axis in ("normal", "tangential"):
            indicator = np.ones(len(parents))
            selected = fields["marked_coarse_face"].astype(bool)
            indicator[fields["coarse_face"][selected]] = 2.0
            return "adapt-prisms", {axis: indicator}
        return "diagnostic", None
    raise ValueError("unsupported study geometry")


def _compute(source, options):
    root, cfg = Path(source), settings(options)

    def identity():
        names = ["settings.json", "runs.json", "observations.json", "comparison.json"]
        return {name: _hash(root / name) for name in names}

    digest = identity()
    original = fsi_study.verify(root)
    receipt = load_json(root / "runs.json")
    plan = receipt["plan"]

    @lru_cache(maxsize=2)
    def load(run):
        return _wall(root / run, receipt["runs"][run])

    meshes, arrays, families = {}, {}, {}
    for axis in DIRECTIONS:
        if axis not in plan:
            continue
        rows = []
        for index, left in enumerate(plan[axis][:-1]):
            j = index + 1 if cfg["comparison"] == "adjacent" else len(plan[axis]) - 1
            right = plan[axis][j]
            coarse, parents, count = load(left["run"])
            fine = load(right["run"])[0]
            xyz, fields, stats = compare(coarse, fine, max_pairs=cfg["max_pairs"])
            error, marking = _indicator(fields, parents, count, coarse, fine, cfg)
            key = f"{axis}-{index + 1}-{j + 1}"
            if error is not None:
                marking["target"], payload = _target(
                    axis, left["recipe"]["geometry"], error, fields, parents
                )
                if payload is not None:
                    marking["file"] = key + ".npz"
                    arrays[marking["file"]] = payload
            mesh_name = key + ".vtu"
            meshes[mesh_name] = meshio.Mesh(
                xyz.reshape(-1, 3),
                [("triangle", np.arange(xyz.size // 3).reshape(-1, 3))],
                cell_data={k: [v] for k, v in fields.items()},
            )
            rows.append(
                dict(
                    coarse_run=left["run"],
                    fine_run=right["run"],
                    coarse_spacing_mm=left["spacing_mm"][axis],
                    fine_spacing_mm=right["spacing_mm"][axis],
                    overlay=mesh_name,
                    indicator=marking,
                    **stats,
                )
            )
        families[axis] = dict(
            original_study_passed=original["families"][axis]["passed"], pairs=rows
        )
    if digest != identity():
        raise ValueError("study changed during wall comparison")
    result = dict(format=1, source_sha256=digest, settings=cfg, families=families)
    return meshes, arrays, result


def _view(meshes, result):
    overlays = {}
    for key, mesh in meshes.items():
        fields = {k: v[0].tolist() for k, v in mesh.cell_data.items()}
        overlays[key] = dict(xyz_mm=(mesh.points * 1000).reshape(-1, 9).tolist(), **fields)
    data = json.dumps(dict(**result, overlays=overlays), allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("study_wall.html").read_text(encoding="utf8")
    html = template.replace("__WALL_DATA__", data.replace("<", r"\u003c"))
    return {"index.html": html.encode("utf8")}


def export(source, options, out):
    meshes, arrays, report = _compute(source, options)
    return publish(out, RECEIPT, meshes, arrays, report, views=_view(meshes, report))


def verify(source, out):
    options = load_json(Path(out) / RECEIPT)["settings"]
    meshes, arrays, report = _compute(source, options)
    return replay(out, RECEIPT, meshes, arrays, report, views=_view(meshes, report))
