"""Selective Tet4/Tet10 elevation by prescribed midside chord errors."""

from pathlib import Path

import meshio
import numpy as np

from . import curved_contact, tube_error
from .bundle_io import _consistent, _hash, _read, _write_json
from .curved_wcn import smooth
from .derived import staging
from .midpoint_constraints import prolongation as prolongation
from .partition import _load, _same_mesh
from .quality import analyze
from .schema import EXTERIOR, SCALES, WALL, keys, load_json, number
from .tet10_quality import EDGE_ORDER
from .tet10_subdivision import audit_recursive
from .tet_smoothing import wcn_settings

_TRI = ((0, 1), (1, 2), (2, 0))
_FILES = ("volume.vtu", "boundaries.vtu", "constraints.npz")


def settings(raw):
    keys(
        raw,
        ("max_chord_error_m",),
        (
            "transition_rings",
            "max_step_fraction",
            "iterations",
            "wcn",
            "max_surface_error_m",
            "max_elevated_cells",
            "surface_contact",
            "surface_bound",
        ),
    )
    cfg = dict(transition_rings=0, max_step_fraction=0.05, iterations=0, max_elevated_cells=250000)
    cfg.update(raw)
    cfg["surface_contact"] = curved_contact.settings(cfg.get("surface_contact", {}))
    cfg["surface_bound"] = tube_error.settings(cfg.get("surface_bound", {}))
    for name in ("max_chord_error_m", "max_step_fraction", "max_surface_error_m"):
        if name in cfg:
            cfg[name] = number(cfg[name], name, positive=False)
            if cfg[name] < 0:
                raise ValueError("negative high-order bound")
    if (
        any(
            type(cfg[k]) is not int
            for k in ("iterations", "transition_rings", "max_elevated_cells")
        )
        or not 0 <= cfg["iterations"] <= 40
        or not 0 <= cfg["transition_rings"] <= 10
        or not 1 <= cfg["max_elevated_cells"] <= 1000000
        or cfg["max_step_fraction"] > 0.25
    ):
        raise ValueError("invalid adaptive Tet10 settings")
    metric = cfg.get("wcn", {})
    keys(metric, (), ("metric", "power"))
    wcn = wcn_settings(metric)
    cfg["wcn"] = {k: wcn[k] for k in ("metric", "power")}
    return cfg


def _edges(p, t):
    u, ix = np.unique(np.sort(t[:, EDGE_ORDER].reshape(-1, 2), axis=1), axis=0, return_inverse=True)
    key = u[:, 0].astype(np.int64) * len(p) + u[:, 1]

    def lookup(e):
        aa, bb = np.sort(e, axis=-1).astype(np.int64).reshape(-1, 2).T
        values = aa * len(p) + bb
        ids = np.searchsorted(key, values)
        if (ids == len(key)).any() or not np.array_equal(key[ids], values):
            raise ValueError("unknown target edge")
        return ids.reshape(e.shape[:-1])

    return u, ix.reshape(-1, 6), lookup


def _tube_targets(p, a, tags, scale, geom):
    from .tube import _profiles

    if geom["type"] != "tube" or "algorithm" in geom:
        raise ValueError("provide edges and targets_m on a non-tube source")
    radius = tube_error.TubeRadius(_profiles(geom["stations"]) * scale)
    selected, xyz = [], []
    for tag in (WALL, EXTERIOR):
        f = a.faces[tags == tag]
        if not len(f):
            continue
        e = np.unique(np.sort(f[:, _TRI].reshape(-1, 2), axis=1), axis=0)
        mid = p[e].mean(axis=1)
        norm = np.linalg.norm(mid[:, 1:], axis=1)
        r = radius(mid[:, 0], tag)
        if (norm < 1e-9 * r).any() or not np.allclose(
            np.linalg.norm(p[e, 1:], axis=2), radius(p[e, 0], tag), rtol=1e-9, atol=1e-14
        ):
            raise ValueError("tube wall geometry differs from its reference")
        mid[:, 1:] *= (r / norm)[:, None]
        selected.append(e)
        xyz.append(mid)
    return np.vstack(selected), np.vstack(xyz), radius


def _resolve_trace(p, t, a, tags, index, trace, mid, requested, error, reference, cfg):
    """Promote complete stars until the tube wall and transition Jacobians pass."""
    limit = cfg.get("max_surface_error_m")
    analytic = isinstance(reference, tube_error.TubeRadius)
    if limit is not None and not analytic:
        raise ValueError("surface error gate requires the analytic tube reference")
    forced = np.zeros(len(error), dtype=bool)
    # Rounding a polar midpoint on an axial edge can move it by a few ulps.
    # Do not grow the high-order region just to recover that difference.
    scale = np.maximum(abs(mid), abs(requested)).max(axis=1)
    changed = error > 64 * np.finfo(float).eps * scale
    history = []
    used = 0
    while True:
        marked = (error > cfg["max_chord_error_m"]) | forced
        high = _mark(index, marked, a, cfg)
        linear = np.zeros(len(error), dtype=bool)
        linear[index[~high]] = True
        geometry = np.where(linear[:, None], mid, requested)
        if not analytic:
            fields = {}
            if reference is not None:
                fields["SampledError_m"] = tube_error.sampled_error(
                    p, a.faces, tags, geometry[trace], reference
                )
            return high, linear, geometry, fields, None
        fields, row = tube_error.measure(
            p, a.faces, tags, geometry[trace], reference, cfg["surface_bound"], limit, used=used
        )
        used += row["patches"]
        available = linear & changed
        if limit is not None and row["max_upper_bound_m"] > limit:
            missed = fields["ErrorUpperBound_m"] > limit
            fixed = missed & ~available[trace].any(axis=1)
            if fixed.any():
                face = int(np.where(fixed, fields["ErrorUpperBound_m"], -1).argmax())
                value = fields["WitnessError_m"][face]
                bound = fields["ErrorUpperBound_m"][face]
                status = "exceeds limit" if value > limit else "unresolved at depth limit"
                raise ValueError(
                    f"tube surface error {status} on face {face}, "
                    f"witness {value:.12g} m, upper bound {bound:.12g} m, limit {limit:.12g} m"
                )
            edges = trace[missed]
            reason = dict(trigger="wall_error", over_limit_or_unresolved=int(missed.sum()))
        else:
            # A curved boundary and a chord-constrained edge can invert a thin
            # element even when elevation of both edges is admissible.
            bad = np.empty(0, dtype=np.intp)
            if high.any():
                ten = np.column_stack([t[high], len(p) + index[high]])
                audit = audit_recursive(np.vstack([p, geometry]), ten)
                bad = np.flatnonzero(high)[audit["status"] != 1]
            if not len(bad):
                row.update(
                    promotion_history=history, total_patches=used, forced_edges=int(forced.sum())
                )
                return high, linear, geometry, fields, row
            edges = index[bad]
            fixed = ~available[edges].any(axis=1)
            if fixed.any():
                raise ValueError(f"nonpositive or unresolved Tet10 at source cell {bad[fixed][0]}")
            reason = dict(
                trigger="jacobian",
                nonpositive=audit["sampled_nonpositive"],
                unresolved=audit["unresolved"],
            )
        if len(history) >= cfg["surface_bound"]["max_promotion_rounds"]:
            raise ValueError("tube order promotion budget exceeded")
        promote = np.unique(edges[available[edges]])
        history.append(
            dict(
                tet10=int(high.sum()),
                promoted_edges=len(promote),
                patches=row["patches"],
                max_witness_m=row["max_witness_m"],
                max_upper_bound_m=row["max_upper_bound_m"],
                **reason,
            )
        )
        forced[promote] = True


def _mark(index, marked, a, cfg):
    high = marked[index].any(axis=1)
    shared = a.neighbors >= 0
    u, v = a.owners[shared], a.neighbors[shared]
    # A material pair always exposes identical polynomial order on both sides.
    for ring in range(cfg["transition_rings"] + 1):
        if ring:
            grow = np.zeros(len(marked), dtype=bool)
            grow[index[high]] = True
            high |= grow[index].any(axis=1)
        while (high[u] != high[v]).any():
            mask = high[u] | high[v]
            high[u[mask]] = True
            high[v[mask]] = True
        if high.sum() > cfg["max_elevated_cells"]:
            raise ValueError("adaptive Tet10 cell budget exceeded")
    return high


def _volume(p, t, high, ten, order_fields, kappa, bounds):
    blocks = []
    data = {name: [] for name in order_fields}
    for kind, mask, conn, score, lower in (
        ("tetra", ~high, t[~high], None, None),
        ("tetra10", high, ten, kappa, bounds),
    ):
        if not mask.any():
            continue
        blocks.append((kind, conn))
        for name, x in order_fields.items():
            data[name].append(x[mask])
        data.setdefault("SourceCellID", []).append(np.flatnonzero(mask))
        data.setdefault("GeometryOrder", []).append(
            np.full(len(conn), 2 if score is not None else 1)
        )
        if lower is None:
            x = p[conn] - p[conn[:, :1]]
            length = np.max(np.abs(x), axis=(1, 2))
            lower = np.linalg.det(x[:, 1:] / length[:, None, None])
        data.setdefault("ScaledDetLowerBound", []).append(lower)
    return meshio.Mesh(p, blocks, cell_data=data)


def elevate(p, t, r, tags, edges, targets, options, *, anatomy=None, reference=None):
    cfg = settings(options)
    p, t, r, tags, edges, targets = map(np.asarray, (p, t, r, tags, edges, targets))
    a = analyze(p, t, r)
    p = p.astype(float, copy=False)
    if (
        tags.shape != (len(a.faces),)
        or tags.dtype.kind not in "iu"
        or edges.ndim != 2
        or edges.shape[1] != 2
        or not len(edges)
        or edges.dtype.kind not in "iu"
        or edges.min() < 0
        or edges.max() >= len(p)
        or targets.shape != (len(edges), 3)
        or targets.dtype.kind not in "fiu"
        or not np.isfinite(targets).all()
    ):
        raise ValueError("invalid adaptive geometry input")
    u, index, lookup = _edges(p, t)
    supplied = lookup(edges)
    if len(np.unique(supplied)) != len(edges):
        raise ValueError("duplicate target edge")
    mid = p[u].mean(axis=1)
    requested = mid.copy()
    # Reproduce the angular coordinate through the solid thickness.
    # Interpolate radius and angle separately on circumferential and diagonal
    # edges. End rings stay in their cap planes. Named trace targets take precedence.
    if reference is not None and np.any(r == 20):
        solid_edges = np.unique(index[r == 20])
        yz = p[u[solid_edges], 1:]
        lengths = np.linalg.norm(yz, axis=2)
        if lengths.min() <= 0:
            raise ValueError("solid tube edge reaches its axis")
        direction = (yz / lengths[:, :, None]).sum(axis=1)
        norms = np.linalg.norm(direction, axis=1)
        if norms.min() < 1e-8:
            raise ValueError("ambiguous polar midpoint")
        requested[solid_edges, 1:] = lengths.mean(axis=1)[:, None] * (direction / norms[:, None])
    requested[supplied] = targets
    error = np.linalg.norm(requested - mid, axis=1)
    if not np.isfinite(error).all():
        raise ValueError("unresolved chord error")
    trace = lookup(a.faces[:, _TRI])
    high, linear, geometry, extra, bound_row = _resolve_trace(
        p, t, a, tags, index, trace, mid, requested, error, reference, cfg
    )
    active = np.unique(index[high])
    locked = linear.copy()
    locked[trace] = True
    locked[supplied] = True
    shared = active[linear[active]]
    interior = active[~locked[active]]
    node = np.full(len(u), -1, dtype=np.int64)
    node[active] = len(p) + np.arange(len(active))
    ten = np.column_stack((t[high], node[index[high]]))
    z = np.vstack((p, geometry[active]))
    audit = None
    smoothing = None
    kappa = bounds = np.empty(0)
    if len(ten):
        if bound_row is None and not audit_recursive(z, ten)["all_positive"]:
            raise ValueError("prescribed curved geometry has nonpositive or unresolved Tet10 cells")
        lengths = np.linalg.norm(p[u[interior, 0]] - p[u[interior, 1]], axis=1)
        limits = cfg["max_step_fraction"] * lengths
        z, kappa, smoothing = smooth(
            z,
            ten,
            node[interior],
            limits,
            cfg["wcn"],
            cfg["iterations"] if cfg["max_step_fraction"] else 0,
        )
        audit = audit_recursive(z, ten)
        if not audit["all_positive"]:
            raise ValueError("curved smoothing lost the positive determinant bound")
        bounds = audit["lower_bound_scaled"]
        protected = active[locked[active]]
        if not np.array_equal(z[node[protected]], geometry[protected]):
            raise ValueError("curved smoothing moved a protected edge")
        geometry[active] = z[len(p) :]
    if not np.array_equal(geometry[shared], mid[shared]):
        raise ValueError("geometric jump at linear/quadratic transition")
    err = float(np.linalg.norm(geometry[supplied] - targets, axis=1).max())
    if err > cfg["max_chord_error_m"]:
        raise ValueError("prescribed midside tolerance exceeded")
    contact = curved_contact.check_surface(p, a.faces, geometry[trace], **cfg["surface_contact"])
    fields = {"RegionID": r}
    if anatomy is not None:
        fields["AnatomyID"] = anatomy
    volume = _volume(z, t, high, ten, fields, kappa, bounds)
    surface_high = high[a.owners]
    face6 = np.column_stack((a.faces[surface_high], node[trace[surface_high]]))
    data = {
        "BoundaryID": tags,
        "OwnerRegion": r[a.owners],
        "OtherSideID": np.where(a.neighbors >= 0, 13, 0),
        "SourceFaceID": np.arange(len(tags)),
    }
    data.update(extra)
    pieces = []
    arrays = {name: [] for name in data}
    for kind, mask, conn in (
        ("triangle", ~surface_high, a.faces[~surface_high]),
        ("triangle6", surface_high, face6),
    ):
        if len(conn):
            pieces.append((kind, conn))
            for name, v in data.items():
                arrays[name].append(v[mask])
    surface = meshio.Mesh(z, pieces, cell_data=arrays)
    constraints = dict(
        slaves=node[shared],
        masters=u[shared],
        weights=np.full((len(shared), 2), 0.5),
        linear_cell_ids=np.flatnonzero(~high),
        quadratic_cell_ids=np.flatnonzero(high),
        midside_edges=u[active],
        midside_ids=node[active],
    )
    report = dict(
        settings=cfg,
        original_nodes=len(p),
        tet4=int((~high).sum()),
        tet10=len(ten),
        midsides=len(active),
        transition_constraints=len(shared),
        free_midsides=len(interior),
        prescribed_edges=len(supplied),
        initial_max_chord_error_m=float(error.max()),
        final_max_chord_error_m=err,
        wcn=smoothing,
        min_scaled_det_lower_bound=float(bounds.min()) if len(ten) else None,
        recursive_subcells=audit["total_subcells_evaluated"] if audit else 0,
        surface_contact=contact,
    )
    if reference is not None:
        old = tube_error.sampled_error(p, a.faces, tags, mid[trace], reference)
        sampled = float(data["SampledError_m"].max())
        report.update(
            initial_max_sampled_error_m=float(old.max()), final_max_sampled_error_m=sampled
        )
        if bound_row is not None:
            report["surface_bound"] = bound_row
    return volume, surface, constraints, report


def _compute(source, config, prescription):
    digest = _hash(source / "manifest.json")
    p, t, r, a, tags, anatomy = _load(source)
    recipe = load_json(source / "recipe.json")
    pre = None
    if prescription is None:
        e, x, ref = _tube_targets(p, a, tags, SCALES[recipe["units"]], recipe["geometry"])
    else:
        pre = _hash(prescription)
        with np.load(prescription, allow_pickle=False) as z:
            if set(z.files) != {"edges", "targets_m"}:
                raise ValueError("expected edges and targets_m")
            e, x, ref = z["edges"], z["targets_m"], None
    volume, skin, cs, row = elevate(p, t, r, tags, e, x, config, anatomy=anatomy, reference=ref)
    if _hash(source / "manifest.json") != digest or (pre and _hash(prescription) != pre):
        raise ValueError("adaptive order input changed")
    row.update(source_manifest_sha256=digest, prescription_sha256=pre, format=1)
    return volume, skin, cs, row


def _validate(dest, mesh, skin, cs, row):
    if {p.name for p in dest.iterdir()} != set(_FILES) | {"order.json"} or any(
        p.is_symlink() for p in dest.iterdir()
    ):
        raise ValueError("adaptive order archive differs")
    row["sha256"] = {k: _hash(dest / k) for k in _FILES}
    if not _consistent(load_json(dest / "order.json"), row):
        raise ValueError("adaptive order receipt differs")
    with np.load(dest / "constraints.npz", allow_pickle=False) as z:
        if set(z.files) != set(cs) or any(
            not np.array_equal(z[k], v) or z[k].dtype.kind != v.dtype.kind for k, v in cs.items()
        ):
            raise ValueError("adaptive order constraints differ")
    for name, data in zip(_FILES[:2], (mesh, skin), strict=True):
        if not _same_mesh(_read(dest / name), data):
            raise ValueError("adaptive order geometry or labels differ")
    return row


def export(source, options, out, prescription=None):
    mesh, skin, cs, row = _compute(
        Path(source), options, None if prescription is None else Path(prescription)
    )
    with staging(out) as stage:
        mesh.write(stage / "volume.vtu")
        skin.write(stage / "boundaries.vtu")
        np.savez_compressed(stage / "constraints.npz", **cs)
        row["sha256"] = {k: _hash(stage / k) for k in _FILES}
        _write_json(stage / "order.json", row)
        _validate(stage, mesh, skin, cs, row)
    return row


def verify(source, out, prescription=None):
    out = Path(out)
    settings = load_json(out / "order.json")["settings"]
    result = _compute(Path(source), settings, None if prescription is None else Path(prescription))
    return _validate(out, *result)
