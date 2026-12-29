"""Generate a regular Cartesian core with Pyramid5/Tet4 transitions or an all-Tet4 fill."""

from pathlib import Path

import meshio
import numpy as np

from . import cut_volume, mesh_archive
from .bundle_io import _consistent, _hash, _write_json
from .collision import check_intersections
from .derived import staging, verify_tet, write_tet
from .domains import label_faces
from .mixed_transition import _PYRAMID, _incidence
from .polyhedral import kernel_point as _center
from .polyhedral import triangulate
from .profile_sweep import _HEX
from .pyramid_quality import pyramid5_metrics
from .quality import _OUTWARD, _metrics, analyze
from .schema import keys, load_json, number
from .topology import source_components

_CUBE = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)


def _hex_vertices(x, faces):
    if len(faces) != 6 or any(len(f) != 4 for f in faces):
        return None
    v = np.unique(np.asarray(faces))
    if len(v) != 8:
        return None
    p = x[v]
    span = np.ptp(p, axis=0)
    if (span <= 0).any():
        return None
    d = np.linalg.norm(((p - p.min(axis=0)) / span)[None, :, :] - _CUBE[:, None, :], axis=2)
    chosen = d.argmin(axis=1)
    if d.min(axis=1).max() > 1.0e-10 or len(np.unique(chosen)) != 8:
        return None
    ordered = v[chosen]
    if {tuple(sorted(f)) for f in faces} != {tuple(sorted(ordered[list(f)])) for f in _HEX}:
        return None
    return ordered


def _improve_centers(p, t, pyramids, target):
    """Maximize each fan's worst Mean Ratio by a bounded epigraph solve."""
    from scipy.optimize import minimize

    _, score = _metrics(p, t)
    candidates = np.unique(t[score < target, 0])
    if pyramids:
        candidates = np.setdiff1d(candidates, np.asarray(pyramids)[:, 4])
    accepted = 0
    if len(candidates) > 20000:
        raise ValueError("too many low-quality fan centers for local fitting")
    order = np.argsort(t[:, 0], kind="stable")
    for k in candidates:
        a, b = np.searchsorted(t[order, 0], [k, k + 1])
        ids = order[a:b]
        ring = p[t[ids, 1:]] - p[k]
        scale = np.max(abs(ring))
        tri = ring / scale
        x, y, z = tri.transpose(1, 0, 2)
        normal = np.cross(y - x, z - x)
        fixed = ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2).sum(axis=1)

        def parts(v):
            q = tri - v[:3]
            norm = fixed + (q * q).sum(axis=(1, 2))
            d = np.einsum("ij,ij->i", normal, q[:, 0])
            s = (v[3] / 12) * norm
            return q, norm, d, s

        def constraint(v):
            _, _, d, s = parts(v)
            return d - 2 * s**1.5

        def derivative(v):
            q, norm, _, s = parts(v)
            coef = -np.sqrt(s) / 4
            return np.column_stack(
                (-normal + (-2 * v[3] * coef[:, None]) * q.sum(axis=1), coef * norm)
            )

        before = score[ids].min()
        result = minimize(
            lambda v: -v[3],
            np.array([0.0, 0.0, 0.0, before]),
            method="SLSQP",
            jac=lambda v: np.array([0.0, 0.0, 0.0, -1.0]),
            bounds=[(-1.0, 1.0)] * 3 + [(0.0, 1.0)],
            constraints={"type": "ineq", "fun": constraint, "jac": derivative},
            options={"maxiter": 60, "ftol": 1.0e-12},
        )
        if not result.success or not np.isfinite(result.x).all():
            continue
        old = p[k].copy()
        p[k] = old + scale * result.x[:3]
        try:
            _, after = _metrics(p, t[ids])
        except ValueError:
            p[k] = old
            continue
        if after.min() > before + 1e-10:
            accepted += 1
        else:
            p[k] = old
    return dict(
        attempted=len(candidates),
        accepted=accepted,
        min_before=float(score.min()),
        mean_before=float(score.mean()),
    )


def generate(a, *, regular=None, fit=None):
    x = a["points"]
    r = a["regions"]
    fs = [
        tuple(a["face_nodes"][i:j].tolist())
        for i, j in zip(a["face_offsets"][:-1], a["face_offsets"][1:], strict=True)
    ]
    cells = [[] for _ in r]
    for k, (i, j) in enumerate(zip(a["owner"], a["neighbor"], strict=True)):
        cells[i].append(k)
        if j >= 0:
            cells[j].append(k)
    extra = []
    centers = np.full(len(r), -1, dtype=np.int64)
    hexes = []
    parent_hex = []
    for i, ids in enumerate(cells):
        if regular is not None and regular[i] and np.all(a["tags"][ids] == 0):
            h = _hex_vertices(x, [fs[k] for k in ids])
            if h is not None:
                parent_hex.append(i)
                hexes.append(h)
                continue
        centers[i] = len(x) + len(extra)
        extra.append(_center(a, i, ids))
    if regular is not None and not len(hexes):
        raise ValueError("no regular interior Cartesian boxes at this resolution")
    tets, pyramids, pt, pp = [], [], [], []
    skin, labels = [], []
    for k, f in enumerate(fs):
        i, j, tag = a["owner"][k], a["neighbor"][k], a["tags"][k]
        if centers[i] < 0 or (j >= 0 and centers[j] < 0):
            if tag or j < 0 or len(f) != 4:
                raise ValueError("unexpected material or boundary face on Cartesian core")
            if centers[i] >= 0:
                pyramids.append((*f[::-1], centers[i]))
                pp.append(i)
            elif centers[j] >= 0:
                pyramids.append((*f, centers[j]))
                pp.append(j)
            continue
        for tri in triangulate(x, f, a["face_centers"][k], a["normals"][k], extra):
            tets.append((centers[i], *tri))
            pt.append(i)
            if j >= 0:
                tets.append((centers[j], *tri[::-1]))
                pt.append(j)
            if tag:
                skin.append(tri)
                labels.append(tag)
    p = np.vstack((x, np.array(extra).reshape(-1, 3)))
    t = np.array(tets, dtype=np.int64).reshape(-1, 4)
    pt = np.asarray(pt, dtype=int)
    f = np.asarray(skin, dtype=int)
    tags = np.asarray(labels)
    check_intersections(p, f, context="fitted Cartesian exterior and interface")
    moves = None
    if fit and fit.get("improve_below"):
        moves = _improve_centers(p, t, pyramids, fit["improve_below"])
    volumes, q = _metrics(p, t)
    if fit and q.min() < fit.get("min_mean_ratio", 0.0):
        raise ValueError(f"fitted Tet4 minimum Mean Ratio {q.min():.6g} below limit")
    info = dict(
        nodes=len(p),
        tet4=len(t),
        hex8=len(hexes),
        pyramid5=len(pyramids),
        min_tet_mean_ratio=float(q.min()),
        min_tet_jacobian_m3=float(6 * volumes.min()),
    )
    if moves is not None:
        info["improvement"] = dict(moves, mean_after=float(q.mean()))
    sums = np.bincount(pt, weights=volumes, minlength=len(r))
    pieces = [("tetra", t)]
    families = [(t, _OUTWARD.tolist())]
    ids = [pt]
    vol = [volumes]
    if len(pyramids):
        py = np.asarray(pyramids, dtype=np.int64)
        props = pyramid5_metrics(p, py)
        span = np.max(np.abs(p[py] - p[py[:, :1]]), axis=(1, 2))
        info["min_pyramid_reduced_jacobian_m3"] = float(
            (props["min_reduced_scaled_jacobian"] * span**3).min()
        )
        pieces.append(("pyramid", py))
        families.append((py, _PYRAMID))
        ids.append(np.asarray(pp, dtype=int))
        sums += np.bincount(pp, weights=props["volume"], minlength=len(r))
        vol.append(props["volume"])
    if hexes:
        h = np.asarray(hexes)
        hv = np.prod(np.ptp(p[h], axis=1), axis=1)
        if not np.isfinite(hv).all() or hv.min() <= 0:
            raise ValueError("invalid regular core volume")
        info["min_box_jacobian_m3"] = float(hv.min())
        pieces.append(("hexahedron", h))
        families.append((h, _HEX))
        ids.append(np.asarray(parent_hex, dtype=int))
        sums[parent_hex] += hv
        vol.append(hv)
    relative = abs(sums / a["volumes"] - 1)
    if not np.isfinite(relative).all() or relative.max() > 1e-8:
        raise ValueError("background volume changed during transition fill")
    info["max_cell_volume_error"] = float(relative.max())
    info["volume_m3"] = float(sums.sum())
    regions = np.concatenate([r[k] for k in ids])
    tagmap = {tuple(sorted(face)): int(tag) for face, tag in zip(f.tolist(), tags, strict=True)}
    if regular is None:
        analysis = analyze(p, t, regions)
        interface_ids = tags == 3 if 20 in regions else np.zeros(len(tags), dtype=bool)
        ext = {
            tuple(sorted(face)): int(tag)
            for face, tag in zip(f[~interface_ids], tags[~interface_ids], strict=True)
        }
        marks = label_faces(analysis, ext)
        if {
            tuple(sorted(face)): int(tag) for face, tag in zip(analysis.faces, marks, strict=True)
        } != tagmap:
            raise ValueError("lost fitted tetrahedral face")
        return (p, t, regions, analysis, marks), info
    for face, i, j in _incidence(families):
        if j >= 0 and regions[i] == regions[j]:
            continue
        mark = tagmap.pop(tuple(sorted(face)), None)
        if mark is None or (j >= 0 and mark != 3):
            raise ValueError("unexpected mixed Cartesian boundary")
    if tagmap:
        raise ValueError("missing mixed Cartesian boundary")
    mesh = meshio.Mesh(
        p, pieces, cell_data={"RegionID": [r[k] for k in ids], "PolyID": ids, "Volume_m3": vol}
    )
    bnd = meshio.Mesh(
        p,
        [("triangle", f)],
        cell_data={"BoundaryID": [tags], "OtherSideID": [np.where((tags == 3) & (20 in r), 13, 0)]},
    )
    return {"volume.vtu": mesh, "boundaries.vtu": bnd}, info


def _compute(source, cfg, all_tet):
    cfg = dict(cfg)
    fit = cfg.pop("fit", {})
    keys(fit, (), ("min_mean_ratio", "improve_below"))
    for k, v in fit.items():
        if not 0 <= number(v, k, positive=False) <= 1:
            raise ValueError("invalid fitted tetrahedron quality controls")
    _, data, report = cut_volume._compute(source, cfg, None)
    mask = data["fragments.npz"].get("RegularCore")
    if not all_tet and mask is None:
        raise ValueError("mixed core requires a Cartesian background")
    product, row = generate(data["polyhedra.npz"], regular=None if all_tet else mask, fit=fit)
    row.update(format=1, background=report)
    if fit:
        row["fit"] = fit
    return product, row


def export(source, options, out, *, all_tet=False):
    data, info = _compute(source, options, all_tet)
    if all_tet:
        with staging(out) as stage:
            info.update(write_tet(stage, *data, fluid_components=source_components(source)))
            _write_json(stage / "fill.json", info)
        return info
    return mesh_archive.publish(out, "fill.json", data, {}, info)


def verify(source, out, *, all_tet=False):
    dest = Path(out)
    stored = load_json(dest / "fill.json")
    cfg = dict(stored["background"]["settings"], fit=stored.get("fit", {}))
    data, info = _compute(source, cfg, all_tet)
    if all_tet:
        p, t, r, _, labels = data
        verify_tet(dest, (p, t, r, labels), fluid_components=source_components(source))
        info.update(
            input_sha256=_hash(dest / "mesh.npz"),
            output_manifest_sha256=_hash(dest / "mesh" / "manifest.json"),
        )
        if not _consistent(stored, info):
            raise ValueError("fitted tetrahedral report differs")
        return info
    return mesh_archive.replay(dest, "fill.json", data, {}, info)
