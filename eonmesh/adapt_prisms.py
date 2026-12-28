"""Rebuild a tagged lumen from two independent per-wall-triangle indicators."""

from pathlib import Path

import meshio
import numpy as np

from . import adaptive_front
from .bundle import _hash, _write_json, build, check
from .collision import check_intersections
from .derived import staging
from .partition import _load
from .schema import FLUID, SCALES, WALL, keys, load_json, number
from .surface_features import classify
from .surface_remesh import _collapse, _edges, _Mesh, _volume


def settings(raw):
    keys(
        raw,
        (),
        (
            "refine_above",
            "coarsen_below",
            "min_layers",
            "max_layers",
            "max_operations",
            "max_edge_length",
            "min_design_coverage",
        ),
    )
    cfg = dict(
        refine_above=1.0,
        coarsen_below=0.25,
        min_layers=1,
        max_layers=64,
        max_operations=10000,
        min_design_coverage=1.0,
    )
    cfg.update(raw)
    for key in ("refine_above", "coarsen_below", "min_design_coverage"):
        cfg[key] = number(cfg[key], key, positive=False)
    if "max_edge_length" in cfg:
        cfg["max_edge_length"] = number(cfg["max_edge_length"], "max_edge_length")
    if (
        not 0 <= cfg["coarsen_below"] < cfg["refine_above"]
        or not 0 <= cfg["min_design_coverage"] <= 1
        or any(type(cfg[key]) is not int for key in ("min_layers", "max_layers", "max_operations"))
        or not 1 <= cfg["min_layers"] <= cfg["max_layers"] <= 1000
        or not 1 <= cfg["max_operations"] <= 200000
    ):
        raise ValueError("invalid prism adaptation controls")
    return cfg


def _marked(p, f, t, indicator, cfg):
    """Choose a disjoint set of wall edges. Splitting affects both incident faces."""
    wall = f[t == WALL]
    high = np.flatnonzero(indicator > cfg["refine_above"])
    adj = {}
    for i, (a, b, c) in enumerate(f.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            adj.setdefault(tuple(sorted((u, v))), []).append(i)
    split = []
    touched = set()
    for i in high[np.argsort(-indicator[high], kind="stable")]:
        face = wall[i].tolist()
        choices = []
        for a, b in zip(face, face[1:] + face[:1]):
            edge = tuple(sorted((a, b)))
            if (
                len(adj[edge]) == 2
                and not touched.intersection(adj[edge])
                and all(t[j] == WALL for j in adj[edge])
            ):
                choices.append((-np.linalg.norm(p[a] - p[b]), edge))
        if choices:
            _, edge = min(choices)
            split.append(edge)
            touched.update(adj[edge])
        if len(split) == cfg["max_operations"]:
            break
    return split, touched


def _tangent(p, f, t, indicator, counts, cfg):
    split, touched = _marked(p, f, t, indicator, cfg)
    feat = classify(p, f, t, sharp_angle_deg=0.001)
    locked = np.zeros(len(p), dtype=bool)
    locked[feat["protected_nodes"]] = True
    locked[f[t != WALL]] = True
    locked[f[t == WALL][indicator >= cfg["coarsen_below"]]] = True
    if touched:
        locked[f[sorted(touched)]] = True
    edges = _edges(f)
    length = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
    limit = cfg.get("max_edge_length", float(2 * np.median(length)))
    mesh = _Mesh(p, f, t, np.full(len(p), limit), locked)
    mapping = np.arange(len(p))
    collapsed = 0
    if len(split) < cfg["max_operations"]:
        for u, v in _collapse(mesh, dict(collapse_below=0.6, max_normal_deg=0.001), None):
            mapping[u] = v
            counts[v] = max(counts[v], counts[u])
            collapsed += 1
            if collapsed + len(split) == cfg["max_operations"]:
                break
    f = mapping[f]
    valid = ~np.any(f == f[:, [1, 2, 0]], axis=1)
    f, t = f[valid], t[valid]
    if split:
        mid = {edge: len(p) + i for i, edge in enumerate(split)}
        edges = np.asarray(split)
        p = np.vstack((p, p[edges].mean(axis=1)))
        counts = np.r_[counts, counts[edges].max(axis=1)]
        updated = []
        codes = []
        for face, tag in zip(f.tolist(), t):
            for k in range(3):
                u, v, w = face[k:] + face[:k]
                m = mid.get(tuple(sorted((u, v))))
                if m is not None:
                    updated.extend(((u, m, w), (m, v, w)))
                    codes.extend([tag, tag])
                    break
            else:
                updated.append(face)
                codes.append(tag)
        f = np.array(updated)
        t = np.array(codes)
    nodes, inv = np.unique(f, return_inverse=True)
    return (
        p[nodes],
        inv.reshape(-1, 3),
        t,
        counts[nodes],
        dict(split=len(split), collapsed=collapsed),
    )


def _counts(root, policy, scale, nodes):
    count = np.full(len(nodes), policy["layers"])
    if "adaptive_front" in policy:
        with np.load(root / "fluid_prisms.npz", allow_pickle=False) as z:
            front = adaptive_front.advance(
                z["adaptive_points"], z["adaptive_faces"], z["adaptive_tags"], policy, scale
            )
        all_counts = np.zeros(len(front.xyz), dtype=int)
        all_counts[front.rings[0][front.columns]] = front.heights
        count = all_counts[nodes]
        if np.any(count < 1):
            raise ValueError("could not trace existing wall layer counts")
    return count


def _prepare(root, fields, cfg):
    points, cells, regions, a, tags, _ = _load(root)
    src = load_json(root / "recipe.json")
    g = src["geometry"]
    if g["type"] != "surface" or "boundary_layer" not in g:
        raise ValueError("expected a verified surface prism bundle")
    scale = SCALES[src["units"]]
    policy = g["boundary_layer"].copy()
    fluid = regions[a.owners] == FLUID
    nodes, inv = np.unique(a.faces[fluid], return_inverse=True)
    p, f, t = points[nodes] / scale, inv.reshape(-1, 3), tags[fluid]
    wall = f[t == WALL]
    ids = np.unique(wall)
    old = _counts(root, policy, scale, nodes[ids])
    if not fields or set(fields) - {"normal", "tangential"}:
        raise ValueError("expected normal and/or tangential indicators")
    for v in fields.values():
        if (
            v.shape != (len(wall),)
            or v.dtype.kind not in "iuf"
            or np.any(v < 0)
            or not np.isfinite(v).all()
        ):
            raise ValueError("expected one finite nonnegative indicator per wall face")
    counts = np.zeros(len(p), dtype=int)
    counts[ids] = old
    if "normal" in fields:
        peak = np.zeros(len(p))
        np.maximum.at(peak, wall.ravel(), np.repeat(fields["normal"], 3))
        counts[ids] = np.clip(
            old + (peak[ids] > cfg["refine_above"]) - (peak[ids] < cfg["coarsen_below"]),
            cfg["min_layers"],
            cfg["max_layers"],
        )
    report = dict(
        input_wall_faces=len(wall),
        input_wedges=load_json(root / "prisms.json")["fluid_wedges"],
        normal_refine_requests=int((counts[ids] > old).sum()),
        normal_coarsen_requests=int((counts[ids] < old).sum()),
        split=0,
        collapsed=0,
    )
    initial = _volume(p, f)
    if "tangential" in fields:
        p, f, t, counts, edits = _tangent(p, f, t, fields["tangential"], counts, cfg)
        report.update(edits)
    if not np.isclose(_volume(p, f), initial, rtol=1.0e-11, atol=0):
        raise ValueError("tangential adaptation changed lumen volume")
    check_intersections(p, f, context="adapted wall")
    wall = f[t == WALL]
    ids = np.unique(wall)
    limits = policy.get("adaptive_front", {}).copy()
    for k in ("branch_repair", "clearance_guard", "feedback_guard"):
        policy.pop(k, None)
    limits.pop("local_limits", None)
    limits.pop("min_full_coverage", None)
    # Spread requested increases to adjacent columns before geometric
    # collision checks. Only change layer count by one across a wall edge.
    edges = np.column_stack((wall.ravel(), wall[:, [1, 2, 0]].ravel()))
    negative = -counts
    adaptive_front._reduce(negative, edges, np.empty((0, 2), int))
    counts = -negative
    ordered = ids[np.lexsort(p[ids].T[::-1])]
    limits.update(
        counts=counts[ordered].tolist(),
        redistribute=True,
        min_layers=min(cfg["min_layers"], int(counts[ids].min())),
    )
    policy.update(layers=int(counts[ids].max()), adaptive_front=limits)
    report["target_layers"] = {
        str(k): int((counts[ids] == k).sum()) for k in np.unique(counts[ids])
    }
    policy.setdefault("wall_spacing", {})
    # The original cap includes the old layer bands. Refill the planar
    # disks from the unchanged port contours to avoid nested cap slivers.
    sizes = g.get("port_sizing", {}).get("sizes", {}).copy()
    default = float(np.median(np.linalg.norm(p[wall[:, 0]] - p[wall[:, 1]], axis=1)))
    for tag in np.unique(t[t != WALL]):
        sizes.setdefault(str(tag), default)
    geometry = {
        k: v
        for k, v in g.items()
        if k
        in ("type", "backend", "min_ratio", "max_volume", "threads", "size", "wall", "core_improve")
    }
    geometry.update(
        path="adapted.vtu",
        face_data="BoundaryID",
        boundary_layer=policy,
        port_sizing=dict(sizes=sizes),
    )
    recipe = dict(src, geometry=geometry)
    report["output_wall_faces"] = len(wall)
    return p, f, t, recipe, report


def export(source, indicators, config, out):
    root, indicators = Path(source), Path(indicators)
    cfg = settings(config)
    identity = _hash(root / "manifest.json")
    field_id = _hash(indicators)
    with np.load(indicators, allow_pickle=False) as z:
        p, f, t, recipe, report = _prepare(root, dict(z), cfg)
    with staging(out) as stage:
        meshio.write_points_cells(
            stage / "adapted.vtu", p, [("triangle", f)], cell_data={"BoundaryID": [t]}
        )
        _write_json(stage / "recipe.json", recipe)
        result = build(stage / "recipe.json", stage / "mesh")
        if check(stage / "mesh") != result:
            raise ValueError("adapted prism readback mismatch")
        prism = load_json(stage / "mesh" / "prisms.json")
        design = prism["adaptive_front"]["design_coverage"]
        if design < cfg["min_design_coverage"]:
            raise ValueError("actual adaptive layer coverage below requested limit")
        if identity != _hash(root / "manifest.json") or field_id != _hash(indicators):
            raise ValueError("adaptation input changed")
        report.update(
            settings=cfg,
            source_manifest_sha256=identity,
            indicators_sha256=field_id,
            output_manifest_sha256=_hash(stage / "mesh" / "manifest.json"),
            output_wedges=prism["fluid_wedges"],
            design_coverage=design,
            actual_layers=prism["adaptive_front"]["layers_by_vertex"],
        )
        _write_json(stage / "adaptation.json", report)
    return report
