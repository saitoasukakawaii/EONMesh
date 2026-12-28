"""Sweep planar Tri3/Quad4 sections by a sequence of oriented planar similarities."""

from pathlib import Path

import meshio
import numpy as np

from . import mesh_archive, quad_profile
from .mixed_transition import _incidence
from .schema import keys, load_json, number
from .wedge_quality import _QUAD, _TRI, _wedge_metrics

_HEX = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _stations(sweep):
    keys(sweep, ("stations", "divisions"), ("min_relative_jacobian", "max_cells", "tet_sides"))
    if sweep.get("tet_sides", "diagonal") not in ("diagonal", "center"):
        raise ValueError("invalid tetrahedral side split")
    stations = sweep["stations"]
    sizes = sweep["divisions"]
    if (
        not isinstance(stations, list)
        or not 2 <= len(stations) <= 1000
        or not isinstance(sizes, list)
        or len(sizes) != len(stations) - 1
    ):
        raise ValueError("invalid sweep stations")
    if any(type(k) is not int or k < 1 for k in sizes) or sum(sizes) > 100000:
        raise ValueError("invalid sweep divisions")
    rows = []
    for obj in stations:
        keys(obj, ("z_mm",), ("scale", "rotation_deg", "translate_mm"))
        shift = np.asarray(obj.get("translate_mm", [0.0, 0.0]))
        if shift.shape != (2,) or shift.dtype.kind not in "fiu" or not np.isfinite(shift).all():
            raise ValueError("expected translation in section plane")
        rows.append(
            [
                number(obj["z_mm"], "z_mm", positive=False),
                number(obj.get("scale", 1), "scale"),
                number(obj.get("rotation_deg", 0), "rotation_deg", positive=False),
                *shift.tolist(),
            ]
        )
    rows = np.asarray(rows)
    if (np.diff(rows[:, 0]) <= 0).any() or np.any(
        abs(np.diff(rows[:, 2])) >= 180 * np.asarray(sizes)
    ):
        raise ValueError("sweep must advance in z with rotation below 180 degrees per interval")
    z, scale, angle, dx, dy = np.vstack(
        [
            *(
                np.linspace(a, b, k, endpoint=False)
                for a, b, k in zip(rows[:-1], rows[1:], sizes, strict=True)
            ),
            rows[-1],
        ]
    ).T
    u = scale * np.exp(1j * np.radians(angle))
    return z, u, dx + 1j * dy


def _profile(data):
    p, faces, loop, layer, q, area = data
    pieces = []
    arrays = {k: [] for k in ("Quality", "Area_m2", "FrontLayer", "ProfileID")}
    for k, name in ((3, "triangle"), (4, "quad")):
        ids = np.asarray([i for i, f in enumerate(faces) if len(f) == k], dtype=int)
        if len(ids):
            pieces.append((name, np.asarray([faces[i] for i in ids])))
            for key, val in zip(arrays, (q[ids], area[ids] * 1.0e-6, layer[ids], ids), strict=True):
                arrays[key].append(val)
    return meshio.Mesh(np.column_stack((p, np.zeros(len(p)))) * 0.001, pieces, cell_data=arrays)


def _mesh(cfg):
    keys(cfg, ("profile",), ("sweep",))
    data = quad_profile.generate(cfg["profile"])
    p, faces, loop, layer, q, area = data
    v = _profile(data)
    n = len(p)
    meshes = {"profile.vtu": v}
    count = sum(len(f) == 4 for f in faces)
    report = dict(
        format=1,
        settings=cfg,
        profile_nodes=n,
        quads=count,
        triangles=len(faces) - count,
        min_profile_quality=float(q.min()),
        area_m2=float(area.sum() * 1.0e-6),
    )
    if "sweep" not in cfg:
        return meshes, report, data
    sweep = cfg["sweep"]
    z, u, shift = _stations(sweep)
    m = len(z) - 1
    maximum = sweep.get("max_cells", 250000)
    if type(maximum) is not int or not 1 <= maximum <= 1000000 or m * len(faces) > maximum:
        raise ValueError("sweep cell budget exceeded")
    xy = u[:, None] * (p[:, 0] + 1j * p[:, 1]) + shift[:, None]
    x = (
        np.stack((xy.real, xy.imag, np.broadcast_to(z[:, None], xy.shape)), axis=-1).reshape(-1, 3)
        * 0.001
    )
    if not np.isfinite(x).all():
        raise ValueError("invalid swept coordinates")
    # Within a section interval the exact bilinear/trilinear interpolation
    # uses u(t)=u0+t delta. det J = dz * |u(t)|^2 * det J_profile.
    du = np.diff(u)
    norm = abs(du) ** 2
    s = np.clip(
        np.divide(-(du.conj() * u[:-1]).real, norm, out=np.zeros_like(norm), where=norm > 0),
        0.0,
        1.0,
    )
    minimum = abs(u[:-1] + s * du) ** 2 * np.diff(z) * 1.0e-9
    integral = (
        (abs(u[:-1]) ** 2 + (u[:-1].conj() * u[1:]).real + abs(u[1:]) ** 2)
        * np.diff(z)
        / 3
        * 1.0e-9
    )
    threshold = number(sweep.get("min_relative_jacobian", 1.0e-9), "min_relative_jacobian")
    cells = []
    blocks = []
    fields = {k: [] for k in ("MinJacobian_m3", "Volume_m3", "ProfileID", "FrontLayer", "RegionID")}
    for piece, ids in zip(v.cells, v.cell_data["ProfileID"], strict=True):
        base = piece.data
        lower = (base[None, :, :] + n * np.arange(m)[:, None, None]).reshape(-1, base.shape[1])
        c = np.hstack((lower, lower + n))
        det = quad_profile.quality(p[base])[1]
        jac = (minimum[:, None] * det).ravel()
        volumes = (integral[:, None] * area[ids]).ravel()
        if base.shape[1] == 3:
            name = "wedge"
            local = _TRI.tolist() + _QUAD.tolist()
            ja, vol = _wedge_metrics(x, c)
            if not np.allclose(vol, volumes, rtol=2e-10, atol=0) or not np.allclose(
                ja, jac, rtol=2e-10, atol=0
            ):
                raise ValueError("analytic swept wedge mismatch")
        else:
            name = "hexahedron"
            local = _HEX
        span = np.max(np.ptp(x[c], axis=1), axis=1)
        if (
            not np.isfinite(jac + volumes).all()
            or np.any(volumes <= 0)
            or np.any(jac <= threshold * span**3)
        ):
            raise ValueError("profile sweep below minimum relative Jacobian")
        cells.append((name, c))
        blocks.append((c, local))
        for key, val in zip(
            fields,
            (jac, volumes, np.tile(ids, m), np.tile(layer[ids], m), np.full(len(c), 10)),
            strict=True,
        ):
            fields[key].append(val)
    wall = {3: [], 4: []}
    tags = {3: [], 4: []}
    for f, _, other in _incidence(blocks):
        if other != -1:
            continue
        k = len(f)
        wall[k].append(f)
        tags[k].append(1 if max(f) < n else 2 if min(f) >= n * m else 3)
    if (
        sum(row.count(1) for row in tags.values()) != len(faces)
        or sum(row.count(2) for row in tags.values()) != len(faces)
        or sum(row.count(3) for row in tags.values()) != len(loop) * m
    ):
        raise ValueError("invalid swept surface face counts")
    meshes["volume.vtu"] = meshio.Mesh(x, cells, cell_data=fields)
    meshes["boundaries.vtu"] = meshio.Mesh(
        x,
        [("triangle" if k == 3 else "quad", np.asarray(wall[k])) for k in wall if wall[k]],
        cell_data={"BoundaryID": [np.asarray(tags[k], dtype=int) for k in tags if wall[k]]},
    )
    report.update(
        nodes=len(x),
        hex8=m * count,
        wedge6=m * (len(faces) - count),
        intervals=m,
        min_jacobian_m3=float(min(a.min() for a in fields["MinJacobian_m3"])),
        volume_m3=float(integral.sum() * area.sum()),
    )
    return meshes, report, data


def export(settings, out):
    meshes, report, _ = _mesh(load_json(settings))
    return mesh_archive.publish(out, "sweep.json", meshes, {}, report)


def verify(out):
    meshes, report, _ = _mesh(load_json(Path(out) / "sweep.json")["settings"])
    return mesh_archive.replay(out, "sweep.json", meshes, {}, report)


def _center_sides(p, t, loop, n, m):
    """Match the bilinear wall volume by using its center on every swept boundary edge."""
    from .tet_subdivision import _batch, _graph

    edge = np.sort(np.column_stack((loop, np.roll(loop, -1))), axis=1)
    low = (edge[None] + n * np.arange(m)[:, None, None]).reshape(-1, 2)
    target = (p[low[:, 0]] + p[low[:, 1]] + p[low[:, 0] + n] + p[low[:, 1] + n]) / 4
    diag = low.copy()
    diag[:, 1] += n
    edges, index, _ = _graph(p, t)
    key = edges[:, 0] * len(p) + edges[:, 1]
    ids = np.searchsorted(key, diag[:, 0] * len(p) + diag[:, 1])
    if (ids == len(key)).any() or not np.array_equal(edges[ids], diag):
        raise ValueError("missing physical wall diagonal")
    selected = np.zeros(len(edges), dtype=bool)
    selected[ids] = True
    x, c, _, _, _, _ = _batch(p, t, edges, index, selected, 5000000)
    x[len(p) + np.searchsorted(np.flatnonzero(selected), ids)] = target
    return x, c


def _tetrahedra(cfg):
    """Triangulate the original profile and extrude its Tri3s in a fixed global order."""
    from .collision import check_intersections
    from .quality import analyze

    meshes, row, (_, faces, loop, _, _, _) = _mesh(cfg)
    if "volume.vtu" not in meshes:
        raise ValueError("tetrahedral sweep requires three-dimensional stations")
    p = meshes["volume.vtu"].points
    n, m = row["profile_nodes"], row["intervals"]
    tri = []
    for f in faces:
        if len(f) == 3:
            tri.append(f)
        else:
            # Select the better of two legal diagonals before extrusion.
            a, b, c, d = f
            choices = np.array([[[a, b, c], [a, c, d]], [[a, b, d], [b, c, d]]])
            scores = quad_profile.quality(p[choices.reshape(-1, 3), :2])[0].reshape(-1, 2)
            tri.extend(choices[np.argmax(scores.min(axis=1))].tolist())
    bottom = np.asarray(tri)
    u, v, w = bottom.T
    flip = np.tile((u > v) ^ (u > w) ^ (v > w), m)
    base = (np.sort(bottom, axis=1)[None, :, :] + np.arange(m)[:, None, None] * n).reshape(-1, 3)
    a, b, c = base.T
    u, v, w = a + n, b + n, c + n
    t = np.column_stack((a, b, c, w, a, v, b, w, a, u, v, w)).reshape(-1, 3, 4)
    t[flip] = t[flip][:, :, [1, 0, 2, 3]]
    t = t.reshape(-1, 4)
    center = cfg["sweep"].get("tet_sides", "diagonal") == "center"
    if center:
        p, t = _center_sides(p, t, loop, n, m)
    r = np.full(len(t), 10)
    result = analyze(p, t, r)
    skin = result.faces
    tags = np.select(
        [skin.max(axis=1) < n, (skin.min(axis=1) >= n * m) & (skin.max(axis=1) < n * (m + 1))],
        [1, 2],
        default=3,
    )
    if np.count_nonzero(tags == 3) != m * (4 if center else 2) * len(loop) or any(
        np.count_nonzero(tags == k) != len(bottom) for k in (1, 2)
    ):
        raise ValueError("tetrahedral sweep skin differs")
    check_intersections(p, skin, context="triangulated sweep exterior")
    measure = float(result.volumes.sum())
    if center and not np.isclose(measure, row["volume_m3"], rtol=1e-11, atol=0):
        raise ValueError("centered wall lost swept volume")
    info = dict(
        settings=cfg,
        cells=len(t),
        profile_triangles=len(tri),
        sweep_volume_m3=row["volume_m3"],
        tetrahedral_volume_m3=measure,
        relative_volume_change=measure / row["volume_m3"] - 1,
        min_mean_ratio=float(result.mean_ratio.min()),
    )
    return (p, t, r, result, tags), info


def export_tet(settings, out):
    from .bundle_io import _write_json
    from .derived import staging, write_tet

    payload, row = _tetrahedra(load_json(settings))
    with staging(out) as root:
        row.update(write_tet(root, *payload))
        _write_json(root / "sweep.json", row)
    return row


def verify_tet_sweep(out):
    from .bundle_io import _consistent, _hash
    from .derived import verify_tet

    root = Path(out)
    saved = load_json(root / "sweep.json")
    (p, t, r, _, tags), row = _tetrahedra(saved["settings"])
    verify_tet(root, (p, t, r, tags))
    row.update(
        input_sha256=_hash(root / "mesh.npz"),
        output_manifest_sha256=_hash(root / "mesh" / "manifest.json"),
    )
    if not _consistent(saved, row):
        raise ValueError("tetrahedral sweep report differs")
    return row
