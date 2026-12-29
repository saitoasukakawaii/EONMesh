"""Insert prismatic layers into a deformable, connectivity-preserving Tet4 core."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .ale_motion import METHODS, _extension, segment_minimum
from .bundle_io import _consistent, _hash, _write_json
from .collision import check_intersections
from .domains import label_faces, split
from .quality import analyze
from .schema import FLUID, SOLID, WALL, keys, load_json, number
from .surface_layers import assemble, prepare_layers
from .surface_layers import settings as layer_settings
from .topology import audit_domains, source_components

BEFORE = "core_before.npz"
REPORT = "insertion.json"


def settings(policy, options):
    layer_settings(policy)
    if {"adaptive_front", "branch_repair", "feedback_guard"} & policy.keys():
        raise ValueError("insertion requires a fixed, one-to-one core wall front")
    keys(
        options,
        (),
        ("method", "min_jacobian", "min_core_quality", "max_cells", "balance_above_deg"),
    )
    opts = dict(
        method="diffusion",
        min_jacobian=0.1,
        min_core_quality=0.0,
        max_cells=2_000_000,
        balance_above_deg=25.0,
    )
    opts.update(options)
    opts["min_jacobian"] = number(opts["min_jacobian"], "minimum swept Jacobian")
    opts["min_core_quality"] = number(opts["min_core_quality"], "min_core_quality", positive=False)
    opts["balance_above_deg"] = number(
        opts["balance_above_deg"], "balance_above_deg", positive=False
    )
    if (
        not 0 <= opts["balance_above_deg"] <= 90
        or opts["method"] not in (*METHODS, "best")
        or opts["min_jacobian"] > 1
        or not 0 <= opts["min_core_quality"] <= 1
        or type(opts["max_cells"]) is not int
        or not 1 <= opts["max_cells"] <= 10_000_000
    ):
        raise ValueError("invalid layer insertion controls")
    return opts


def _deform(fluid, front, skin, opts):
    p, t = fluid.points, fluid.cells
    a = analyze(p, t, np.full(len(t), FLUID))
    trials = []
    best = None
    methods = (
        ("diffusion", "spring", "elasticity") if opts["method"] == "best" else (opts["method"],)
    )
    for method in methods:
        u = np.zeros_like(p)
        u[skin] = front.inner - p[skin]
        _extension(p, t, a.volumes, skin, method)(u)
        q = p + u
        q[skin] = front.inner
        jac, tau = segment_minimum(p, q, t, a.volumes)
        k = int(jac.argmin())
        trial = dict(
            method=method,
            min_jacobian=float(jac[k]),
            worst_core_cell=k,
            at=float(tau[k]),
            accepted=False,
        )
        trials.append(trial)
        if jac[k] < opts["min_jacobian"]:
            continue
        after = analyze(q, t, np.full(len(t), FLUID))
        score = float(after.mean_ratio.min())
        trial["min_core_quality"] = score
        if score < opts["min_core_quality"]:
            continue
        trial["accepted"] = True
        rank = (score, float(jac[k]))
        if best is None or rank > best[0]:
            best = rank, q, trial
    if best is None:
        raise ValueError(f"core deformation failed swept Jacobian or quality limit: {trials}")
    _, q, chosen = best
    return q, dict(
        method=chosen["method"],
        trials=trials,
        min_core_quality_before=float(a.mean_ratio.min()),
        min_core_quality_after=chosen["min_core_quality"],
        min_jacobian=chosen["min_jacobian"],
    )


def insert(p, t, r, boundary, policy, options, scale, *, march=None, fluid_components=1):
    opts = settings(policy, options)
    a = analyze(p, t, r)
    labels = label_faces(a, boundary)
    domains = split(p, t, r, a, labels)
    geometry = dict(type="tet_mesh", fluid_components=fluid_components)
    if not audit_domains(domains, geometry=geometry)["strict_pass"]:
        raise ValueError("insertion requires strict input topology")
    fluid = domains[0]
    m = len(fluid.cells)
    layers = policy["layers"]
    wall = fluid.faces[fluid.tags == WALL]
    if len(t) + 3 * len(wall) * layers > opts["max_cells"]:
        raise ValueError("insertion would exceed max_cells")
    check_intersections(p, a.faces, context="input Tet4 skin and interfaces")
    skin, inv = np.unique(fluid.faces, return_inverse=True)
    front = prepare_layers(
        fluid.points[skin],
        inv.reshape(-1, 3),
        fluid.tags,
        dict(boundary_layer=policy, port_sizing={}, insertion=opts),
        scale=scale,
    )
    core, stats = _deform(fluid, front, skin, opts)
    if march is None:
        x, c, f, tags, layout = assemble(front, (core, fluid.cells, fluid.faces, fluid.tags))
    else:
        from .march_priority import sweep

        x, c, f, tags, evidence = sweep(front, core, fluid, march)
        layout = None
        stats.update(evidence)
    # Old interface IDs remain attached to the solid and the wall. Add duplicates
    # for their displaced core images, then the intermediate layers.
    wall_ids = np.unique(wall)
    w = len(wall_ids)
    n = len(p)
    orig = fluid.global_ids
    extra = np.arange(n, n + w * layers)
    mapping = np.r_[orig, extra[w:], orig[wall_ids]]
    mapping[wall_ids] = extra[:w]
    points = np.vstack((p, np.empty((len(extra), 3))))
    points[mapping] = x
    cells = t.copy()
    cells[r == FLUID] = mapping[fluid.cells]
    cells = np.vstack((cells, mapping[c[m:]]))
    regions = np.r_[r, np.full(len(c) - m, FLUID)]
    if layout is not None:
        layout["wedges"] = mapping[layout["wedges"]]
        layout["tetra_ids"] += len(t) - m
    if not np.array_equal(points[orig[wall_ids]], p[orig[wall_ids]]):
        raise ValueError("displaced the original wall")
    if len(domains) == 2:
        solid = domains[1]
        if not np.array_equal(points[solid.global_ids], solid.points):
            raise ValueError("displaced the original solid")
    ext = {
        tuple(sorted(row)): int(tag)
        for row, tag in zip(mapping[f], tags, strict=True)
        if len(domains) == 1 or tag != WALL
    }
    for face, tag in zip(a.faces[r[a.owners] == SOLID], labels[r[a.owners] == SOLID], strict=True):
        ext[tuple(sorted(face))] = int(tag)
    b = analyze(points, cells, regions)
    new_labels = label_faces(b, ext)
    old_wall = np.sort(a.faces[labels == WALL], axis=1)
    new_wall = np.sort(b.faces[new_labels == WALL], axis=1)
    if set(map(tuple, old_wall)) != set(map(tuple, new_wall)):
        raise ValueError("wall connectivity changed during layer insertion")
    for code in np.unique(fluid.tags):

        def patch_area(coords, faces):
            first, second, third = coords[faces.T]
            return np.linalg.norm(np.cross(second - first, third - first), axis=1).sum() / 2

        before = patch_area(fluid.points, fluid.faces[fluid.tags == code])
        after = patch_area(x, f[tags == code])
        if not np.isclose(before, after, atol=0, rtol=2e-9):
            raise ValueError("insertion changed physical patch area")
    check_intersections(points, b.faces, context="layered skin and interfaces")
    volume_error = float(b.volumes[regions == FLUID].sum() / a.volumes[r == FLUID].sum() - 1)
    if abs(volume_error) > 1e-10:
        raise ValueError("layer insertion changed fluid volume")
    stats.update(
        input_cells=len(t),
        core_cells=m,
        solid_cells=len(t) - m,
        added_cells=len(c) - m,
        added_nodes=len(extra),
        wall_nodes=w,
        wall_triangles=len(wall),
        fluid_wedges=len(layout["wedges"]) if layout is not None else 0,
        volume_error=volume_error,
        controls=opts,
        core_offset=n,
        max_core_displacement_m=float(np.linalg.norm(core - fluid.points, axis=1).max() * scale),
    )
    return points * scale, cells, regions, ext, layout, stats


def verify(directory, geom, scale, digest, p, t, r, labels):
    from .tet_mesh import generate

    source = directory / BEFORE
    if _hash(source) != digest or "untangle" in geom:
        raise ValueError("layer insertion source mismatch")
    x, c, m, exterior, layout, stats = generate(geom, scale, source)
    if (
        not np.array_equal(c, t)
        or not np.array_equal(m, r)
        or p.shape != x.shape
        or not np.allclose(x, p, rtol=1e-13, atol=np.ptp(p, axis=0).max() * 1e-14)
        or not np.array_equal(label_faces(analyze(x, c, m), exterior), labels)
        or not _consistent(load_json(directory / REPORT), stats)
    ):
        raise ValueError("layer insertion replay differs")
    with np.load(directory / "fluid_prisms.npz", allow_pickle=False) as z:
        if set(z.files) != set(layout) or any(
            not np.array_equal(z[k], v) for k, v in layout.items()
        ):
            raise ValueError("layer insertion identities differ")


def export(source, controls, destination):
    from .bundle import build
    from .transform import _input

    keys(controls, ("boundary_layer",), ("insertion",))
    settings(controls["boundary_layer"], controls.get("insertion", {}))
    p, t, r, a, labels, _ = _input(source)
    ext = a.neighbors < 0
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        np.savez_compressed(
            root / BEFORE,
            format=1,
            points=p,
            cells=t,
            regions=r,
            exterior_faces=a.faces[ext],
            exterior_tags=labels[ext],
        )
        recipe = dict(version=1, units="m", geometry=dict(type="tet_mesh", path=BEFORE, **controls))
        if source_components(source) == 2:
            recipe["geometry"]["fluid_components"] = 2
        _write_json(root / "recipe.json", recipe)
        build(root / "recipe.json", destination)
    return load_json(Path(destination) / REPORT)
