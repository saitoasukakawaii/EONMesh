"""Substep and remesh a prescribed Tet4 ALE trajectory at valid configurations.

Nodal material samples travel with vertices. Cell densities carry integrated
material per cell. Regridding transfers all columns (including history) in
the same current configuration. This does not integrate a physical PDE.
"""

from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np

from .ale_motion import METHODS, _extension, segment_minimum
from .bundle import _consistent, _hash, _write_json
from .collision import check_intersections
from .derived import staging, verify_tet, write_tet
from .domains import label_faces, split
from .edge_contraction import _boundary
from .quality import analyze
from .schema import keys, load_json, number
from .surface import fill_core, validate_core
from .topology import source_components
from .transform import _input


@dataclass
class State:
    points: np.ndarray
    cells: np.ndarray
    regions: np.ndarray
    tags: np.ndarray
    boundary: np.ndarray
    nodal: np.ndarray | None
    cell_density: np.ndarray | None


def settings(raw):
    cfg = dict(
        method="diffusion",
        remesher="auto",
        min_jacobian=0.1,
        min_mean_ratio=0.0,
        max_remeshes=8,
        max_halvings=8,
        max_pairs=1000000,
        max_cells=500000,
    )
    keys(raw, (), (*cfg, "max_volume_m3"))
    cfg.update(raw)
    if cfg["method"] not in METHODS or cfg["remesher"] not in ("auto", "local", "tetgen"):
        raise ValueError("invalid motion method or remesher")
    for k, low, high in (
        ("max_remeshes", 0, 128),
        ("max_halvings", 1, 20),
        ("max_pairs", 1, 10000000),
        ("max_cells", 1, 3000000),
    ):
        if type(cfg[k]) is not int or not low <= cfg[k] <= high:
            raise ValueError("invalid adaptive motion budget " + k)
    if (
        not 0 < number(cfg["min_jacobian"], "min_jacobian") < 1
        or not 0 <= number(cfg["min_mean_ratio"], "min_mean_ratio", positive=False) < 1
    ):
        raise ValueError("invalid adaptive motion quality limit")
    if "max_volume_m3" in cfg:
        number(cfg["max_volume_m3"], "max_volume_m3")
    return cfg


def _refill(state, a, cfg):
    """Remesh each material separately. Only the immutable trace IDs are shared."""
    p, t, r = state.points, state.cells, state.regions
    ids = state.boundary
    trace = np.full(len(p), -1)
    trace[ids] = np.arange(len(ids))
    xyz = [p[ids]]
    cells = []
    regions = []
    for dom in split(p, t, r, a, state.tags):
        nodes, inv = np.unique(dom.faces, return_inverse=True)
        face = inv.reshape(-1, 3)
        q = dom.points[nodes]
        volume = a.volumes[r == dom.region]
        maxvol = cfg.get("max_volume_m3", float(volume.max()))
        if float(volume.sum()) / maxvol > cfg["max_cells"]:
            raise ValueError("remeshing volume exceeds cell budget")
        # Normalize coordinates to avoid unit-dependent absolute tolerances.
        scale = np.max(np.ptp(q, axis=0))
        unit = (q - q[0]) / scale
        fill = fill_core(unit, face, dom.tags, {"max_volume": float(maxvol / scale**3)})
        _, _, mapping = validate_core(unit, face, dom.tags, fill)
        x, c = fill[:2]
        index = np.full(len(x), -1)
        index[mapping] = trace[dom.global_ids[nodes]]
        free = index < 0
        index[free] = sum(len(v) for v in xyz) + np.arange(free.sum())
        xyz.append(x[free] * scale + q[0])
        cells.append(index[c])
        regions.append(np.full(len(c), dom.region))
    return np.vstack(xyz), np.vstack(cells), np.concatenate(regions), np.arange(len(ids))


def _geometry(state, a, cfg):
    from . import cavity

    p, t, r = state.points, state.cells, state.regions
    if cfg["remesher"] != "tetgen":
        c, reg, ops = cavity.improve(
            p,
            t,
            r,
            dict(
                target=min(1.0, max(0.1, float(a.mean_ratio.min()) * 1.2)),
                passes=1,
                max_operations=32,
                min_quality=1.0e-10,
                enable_44=True,
            ),
        )
        if ops:
            return (p, c, reg, state.boundary), "local"
        if cfg["remesher"] == "local":
            raise ValueError("no quality-improving local remesh")
    return _refill(state, a, cfg), "tetgen"


def _remesh(state, a, cfg):
    p, t, r = state.points, state.cells, state.regions
    (x, c, m, ids), method = _geometry(state, a, cfg)
    if len(c) > cfg["max_cells"]:
        raise ValueError("adaptive motion exceeded cell budget")
    b = analyze(x, c, m, min_mean_ratio=cfg["min_mean_ratio"])
    if not np.array_equal(p[state.boundary], x[ids]):
        raise ValueError("remesh shifted controlled boundary nodes")
    old = np.full(len(p), -1)
    new = np.full(len(x), -1)
    old[state.boundary] = np.arange(len(ids))
    new[ids] = np.arange(len(ids))
    marks = {
        tuple(sorted(ids[old[face]])): int(tag)
        for face, tag, neighbor in zip(a.faces, state.tags, a.neighbors)
        if neighbor < 0
    }
    tags = label_faces(b, marks)
    if _boundary(a, r, old, state.tags) != _boundary(b, m, new, tags) or not np.array_equal(
        np.sort(ids), np.unique(b.faces)
    ):
        raise ValueError("remesh changed oriented faces or material labels")
    for k in np.unique(r):
        if not np.isclose(a.volumes[r == k].sum(), b.volumes[m == k].sum(), rtol=1.0e-11, atol=0):
            raise ValueError("remesh changed material volume")
    report = dict(method=method, before=len(t), after=len(c), min_quality=float(b.mean_ratio.min()))
    nodal, density = None, None
    if state.nodal is not None:
        from .p1_projection import project

        nodal, _, report["p1"] = project(
            p,
            t,
            r,
            x,
            c,
            m,
            state.nodal,
            fixed_nodes=ids,
            fixed_values=state.nodal[state.boundary],
            max_pairs=cfg["max_pairs"],
        )
    if state.cell_density is not None:
        from .conservative_remap import build_map

        overlap = build_map(p, t, r, x, c, m, max_pairs=cfg["max_pairs"])
        density, report["p0"] = overlap.apply(state.cell_density)
    return State(x, c, m, tags, ids, nodal, density), b, report


def _field(value, n):
    if value is None:
        return None
    v = np.asarray(value)
    if (
        v.ndim not in (1, 2)
        or len(v) != n
        or v.size == 0
        or v.dtype.kind not in "iuf"
        or not np.isfinite(v).all()
    ):
        raise ValueError("expected finite scalar or multicolumn history")
    return v.astype(float)


def frames(
    points, cells, regions, tags, node_ids, displacement_m, config, *, nodal=None, cell_density=None
):
    cfg = settings(config)
    p, t, r, labels, ids, d = map(
        np.asarray, (points, cells, regions, tags, node_ids, displacement_m)
    )
    a = analyze(p, t, r, min_mean_ratio=cfg["min_mean_ratio"])
    original = np.unique(a.faces)
    if (
        labels.shape != (len(a.faces),)
        or labels.dtype.kind not in "iu"
        or np.any(labels < 1)
        or len(t) > cfg["max_cells"]
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or not np.isin(ids, original).all()
        or len(np.unique(ids)) != len(ids)
        or d.ndim != 3
        or d.shape[1:] != (len(ids), 3)
        or not len(d)
        or d.dtype.kind not in "iuf"
        or not np.isfinite(d).all()
    ):
        raise ValueError("invalid adaptive motion input")
    state = State(
        p.astype(float),
        t.astype(np.int64),
        r,
        labels,
        original,
        _field(nodal, len(p)),
        _field(cell_density, len(t)),
    )
    split(p, t, r, a, labels)
    check_intersections(state.points, a.faces, context="initial motion surfaces")
    reference = a.volumes
    remeshes = 0
    for frame, offset in enumerate(d, 1):
        goal = p[original].astype(float)
        goal[np.searchsorted(original, ids)] += offset
        remaining = 1.0
        segments = []
        while remaining > 0:
            start = state.points
            u = np.zeros_like(start)
            u[state.boundary] = goal - start[state.boundary]
            try:
                _extension(start, state.cells, a.volumes, state.boundary, cfg["method"])(u)
            except np.linalg.LinAlgError as exc:
                raise ValueError("singular motion extension") from exc
            if not np.isfinite(u).all():
                raise ValueError("nonfinite adaptive displacement")
            for halves in range(cfg["max_halvings"] + 1):
                s = 2.0 ** (-halves)
                x = start + s * u
                if not halves:
                    x[state.boundary] = goal
                min_det = float(segment_minimum(start, x, state.cells, reference)[0].min())
                if min_det < cfg["min_jacobian"]:
                    continue
                try:
                    b = analyze(x, state.cells, state.regions, min_mean_ratio=cfg["min_mean_ratio"])
                    check_intersections(x, b.faces, context="moving boundary")
                except ValueError:
                    continue
                break
            else:
                # An accepted previous frame may sit exactly on its Jacobian
                # floor. Regrid that configuration once before giving up.
                if segments or remeshes >= cfg["max_remeshes"]:
                    raise ValueError(f"motion frame {frame}: no admissible substep")
                state, a, event = _remesh(state, a, cfg)
                reference = a.volumes
                remeshes += 1
                segments.append(dict(frame_fraction=0.0, remesh=event))
                continue
            density = state.cell_density
            if density is not None:
                ratio = a.volumes / b.volumes
                density = density * ratio.reshape((-1,) + (1,) * (density.ndim - 1))
                if not np.isfinite(density).all():
                    raise ValueError("nonfinite advected density")
            state = State(
                x, state.cells, state.regions, state.tags, state.boundary, state.nodal, density
            )
            remaining *= 1 - s
            a = b
            segment = dict(
                frame_fraction=1.0 - remaining,
                min_swept_jacobian=min_det,
                min_mean_ratio=float(b.mean_ratio.min()),
            )
            if remaining:
                if remeshes >= cfg["max_remeshes"]:
                    raise ValueError("adaptive motion remeshing budget exhausted")
                state, a, segment["remesh"] = _remesh(state, a, cfg)
                reference = a.volumes
                remeshes += 1
            segments.append(segment)
        if not np.array_equal(state.points[state.boundary], goal):
            raise ValueError("motion endpoint does not match prescribed boundary")
        yield state, dict(step=frame, segments=segments, remeshes=remeshes)


def _load(source, motion):
    previous = (source / "motion.json").is_file() and not (source / "manifest.json").exists()
    mesh = source / "mesh" if previous else source
    source_id = _hash(mesh / "manifest.json")
    motion_id = _hash(motion)
    p, t, r, _, tags, _ = _input(mesh)
    with np.load(motion, allow_pickle=False) as data:
        names = {"node_ids", "displacement_m"}
        if not names <= set(data.files) <= names | {"nodal", "cell_density"}:
            raise ValueError(
                "motion NPZ requires node_ids, displacement_m and optional material fields"
            )
        values = dict(data)
    report = dict(source_manifest_sha256=source_id, motion_sha256=motion_id)
    count = source_components(mesh)
    if count == 2:
        report["fluid_components"] = count
    if previous:
        prior = load_json(source / "motion.json")
        state_id = _hash(source / "state.npz")
        if prior["state_sha256"] != state_id or prior["output_manifest_sha256"] != source_id:
            raise ValueError("inconsistent motion continuation state")
        with np.load(source / "state.npz", allow_pickle=False) as z:
            for key in ("nodal", "cell_density"):
                if key in z:
                    if key in values:
                        raise ValueError("cannot overwrite continuation history")
                    values[key] = z[key]
        report["prior_state_sha256"] = state_id
    return (p, t, r, tags), values, report


def export(source, motion, controls, out):
    source, motion = Path(source), Path(motion)
    cfg = settings(controls)
    (p, t, r, tags), values, report = _load(source, motion)
    initial = report.copy()
    report.update(settings=cfg, frames=[])
    with staging(out) as root:
        for state, record in frames(p, t, r, tags, config=cfg, **values):
            path = root / f"frame_{record['step']:06d}.vtu"
            nodal = {} if state.nodal is None else {"MaterialP1": state.nodal}
            cell = {} if state.cell_density is None else {"DensityP0": [state.cell_density]}
            meshio.write_points_cells(
                path,
                state.points,
                [("tetra", state.cells)],
                point_data=nodal,
                cell_data={"RegionID": [state.regions], **cell},
            )
            saved = meshio.read(path)
            if (
                not np.array_equal(saved.points, state.points)
                or not np.array_equal(saved.cells[0].data, state.cells)
                or not np.array_equal(saved.cell_data["RegionID"][0], state.regions)
                or any(not np.array_equal(saved.point_data[k], v) for k, v in nodal.items())
                or any(not np.array_equal(saved.cell_data[k][0], v[0]) for k, v in cell.items())
            ):
                raise ValueError("adaptive motion frame readback mismatch")
            record.update(file=path.name, sha256=_hash(path))
            report["frames"].append(record)
        a = analyze(state.points, state.cells, state.regions)
        report.update(
            write_tet(
                root,
                state.points,
                state.cells,
                state.regions,
                a,
                state.tags,
                fluid_components=report.get("fluid_components", 1),
            )
        )
        fields = {
            k: v
            for k, v in (("nodal", state.nodal), ("cell_density", state.cell_density))
            if v is not None
        }
        np.savez_compressed(
            root / "state.npz",
            boundary_nodes=state.boundary,
            original_boundary_nodes=np.unique(analyze(p, t, r).faces),
            **fields,
        )
        report["state_sha256"] = _hash(root / "state.npz")
        if _load(source, motion)[2] != initial:
            raise ValueError("mesh or motion input changed")
        _write_json(root / "motion.json", report)
    return report


def verify(source, motion, out):
    root = Path(out)
    saved = load_json(root / "motion.json")
    args, values, record = _load(Path(source), Path(motion))
    cfg = settings(saved["settings"])
    record.update(settings=cfg, frames=[])
    for state, event in frames(*args, config=cfg, **values):
        path = root / f"frame_{event['step']:06d}.vtu"
        actual = meshio.read(path)
        if (
            not np.array_equal(actual.points, state.points)
            or not np.array_equal(actual.get_cells_type("tetra"), state.cells)
            or not np.array_equal(actual.cell_data["RegionID"][0], state.regions)
            or not np.array_equal(actual.point_data.get("MaterialP1"), state.nodal)
            or not np.array_equal(actual.cell_data.get("DensityP0", [None])[0], state.cell_density)
        ):
            raise ValueError("adaptive motion replay differs")
        event.update(file=path.name, sha256=_hash(path))
        record["frames"].append(event)
    verify_tet(
        root,
        (state.points, state.cells, state.regions, state.tags),
        fluid_components=record.get("fluid_components", 1),
    )
    with np.load(root / "state.npz", allow_pickle=False) as z:
        if (
            not np.array_equal(state.boundary, z["boundary_nodes"])
            or not np.array_equal(z["original_boundary_nodes"], np.unique(analyze(*args[:3]).faces))
            or not np.array_equal(z.get("nodal"), state.nodal)
            or not np.array_equal(z.get("cell_density"), state.cell_density)
        ):
            raise ValueError("invalid saved adaptive state")
    record.update(
        state_sha256=_hash(root / "state.npz"),
        input_sha256=_hash(root / "mesh.npz"),
        output_manifest_sha256=_hash(root / "mesh" / "manifest.json"),
    )
    if not _consistent(record, saved):
        raise ValueError("adaptive motion report mismatch")
    return record
