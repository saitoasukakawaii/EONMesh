"""Alternating conservative Tet4 edits with per-stage rollback and locked traces."""

from collections import Counter
from itertools import combinations

import numpy as np

from . import cavity, repair
from .edge_coarsening import _regional_ok, coarsen_edges
from .edge_contraction import _boundary
from .quality import _metrics, analyze
from .schema import keys, number
from .tet_star import _children, edge_sets

OPS = ("collapse", "flip", "smooth", "insert")


def settings(cfg):
    keys(
        cfg,
        (),
        (
            "target",
            "require_target",
            "floor",
            "passes",
            "operations",
            "max_edits",
            "search",
            "collapse_fraction",
            "smoothing",
        ),
    )
    target = number(cfg.get("target", 0.45), "improve target")
    floor = number(cfg.get("floor", 0.01), "improve floor")
    factor = number(cfg.get("collapse_fraction", 0.5), "collapse_fraction")
    ops = cfg.get("operations", list(OPS))
    if (
        not isinstance(ops, list)
        or not ops
        or any(v not in (*OPS, "ring", "cavity", "front") for v in ops)
        or len(set(ops)) != len(ops)
    ):
        raise ValueError("invalid or duplicate Tet4 operations")
    passes = cfg.get("passes", 2)
    limit = cfg.get("max_edits", 12)
    search = cfg.get("search", 64)
    if (
        type(cfg.get("require_target", False)) is not bool
        or not floor <= target <= 1
        or factor > 2
        or type(passes) is not int
        or not 1 <= passes <= 10
        or type(limit) is not int
        or not 1 <= limit <= 200
        or type(search) is not int
        or not 1 <= search <= 200
    ):
        raise ValueError("invalid Tet4 improve controls")
    smooth = cfg.get("smoothing", {})
    if not isinstance(smooth, dict) or {"passes", "max_moves", "target"} & smooth.keys():
        raise ValueError("improve sets the smoothing budgets and target")
    repair.settings(smooth)
    return dict(
        target=target,
        floor=floor,
        passes=passes,
        max_edits=limit,
        operations=ops,
        search=search,
        collapse_fraction=factor,
        smoothing=smooth,
        **({"require_target": True} if cfg.get("require_target") else {}),
    )


def _insert(p, t, r, a, control):
    """Try the long edges of the worst cells. A complete edge star is mandatory."""
    target = control["target"]
    poor = np.flatnonzero(a.mean_ratio < target)
    poor = poor[np.argsort(a.mean_ratio[poor], kind="stable")[: control["search"]]]
    boundary, shared = edge_sets(a)
    candidates = {}
    for i in poor:
        for e in combinations(sorted(t[i].tolist()), 2):
            if e not in boundary and e not in shared and e not in candidates:
                candidates[e] = []
    if not candidates:
        return p, t, r, []
    for i, row in enumerate(t.tolist()):
        for edge in combinations(sorted(row), 2):
            if edge in candidates:
                candidates[edge].append(i)
    trials = []
    coords = {tuple(x) for x in p}
    for edge, ids in candidates.items():
        if len(ids) < 3 or np.ptp(r[ids]) != 0:
            continue
        orig = t[ids]
        local, inv = np.unique(orig, return_inverse=True)
        subedge = np.searchsorted(local, edge)
        children = _children(inv.reshape(-1, 4), subedge, len(local))
        middle = (p[edge[0]] + p[edge[1]]) / 2
        if tuple(middle) in coords:
            continue
        try:
            volume, score = _metrics(np.vstack((p[local], middle)), children)
        except ValueError:
            continue
        gain = score.min() - a.mean_ratio[ids].min()
        if (
            gain > 1.0e-12
            and score.min() >= control["floor"]
            and score.mean() >= a.mean_ratio[ids].mean()
            and np.allclose(volume.reshape(-1, 2).sum(axis=1), a.volumes[ids], rtol=1.0e-12, atol=0)
        ):
            trials.append((-float(gain), edge, middle, ids, local))
    used = set()
    fresh, blocks, labels, log = [], [], [], []
    keep = np.ones(len(t), dtype=bool)
    for neg, edge, x, ids, vertices in sorted(trials, key=lambda row: row[:2]):
        if used.intersection(vertices) or tuple(x) in coords:
            continue
        mid = len(p) + len(fresh)
        coords.add(tuple(x))
        used.update(vertices)
        fresh.append(x)
        keep[ids] = False
        blocks.append(_children(t[ids], edge, mid))
        labels.append(np.repeat(r[ids], 2))
        log.append(dict(edge=list(edge), midpoint=mid, old_cells=ids, gain=-neg))
        if len(log) == control["max_edits"]:
            break
    if not log:
        return p, t, r, []
    return (
        np.vstack((p, fresh)),
        np.vstack([t[keep], *blocks]),
        np.concatenate([r[keep], *labels]),
        log,
    )


def _stage(kind, p, t, r, a, tags, cfg):
    floor, target, limit = cfg["floor"], cfg["target"], cfg["max_edits"]
    ids = np.arange(len(p))
    if kind == "collapse":
        from .tet_angles import _PAIRS

        poor = t[a.mean_ratio < target]
        lengths = np.linalg.norm(p[poor[:, _PAIRS[:, 0]]] - p[poor[:, _PAIRS[:, 1]]], axis=2)
        maxlen = float(np.median(lengths) * cfg["collapse_fraction"])
        result = coarsen_edges(
            p,
            t,
            r,
            tags=tags,
            max_edge_length=maxlen,
            target_quality=target,
            min_quality=floor,
            max_operations=limit,
            max_attempts=cfg["search"],
        )
        return (
            result.points,
            result.cells,
            result.regions,
            result.point_ids,
            result.report["accepted_operations"],
            result.report["operations"],
        )
    if kind == "flip":
        # Limit the full cavity search to the bottom tail by quality.
        stop = np.partition(a.mean_ratio, min(len(t) - 1, cfg["search"] - 1))[
            min(len(t) - 1, cfg["search"] - 1)
        ]
        threshold = min(target, float(np.nextafter(stop, np.inf)))
        if threshold < floor:
            threshold = floor
        new, labels, log = cavity.improve(
            p,
            t,
            r,
            dict(
                target=threshold, passes=1, min_quality=floor, max_operations=limit, enable_44=True
            ),
        )
        return p, new, labels, ids, len(log), log
    if kind in ("ring", "cavity"):
        from . import tet_cavity, tet_ring

        operator = tet_ring if kind == "ring" else tet_cavity
        cells, regions, log = operator.improve(p, t, r, a, cfg)
        return p, cells, regions, ids, len(log), log
    if kind in ("insert", "front"):
        from . import tet_front

        operation = tet_front.improve if kind == "front" else _insert
        q, tt, rr, log = operation(p, t, r, a, cfg)
        return q, tt, rr, np.r_[ids, np.full(len(log), -1, dtype=int)], len(log), log
    moved, _, log = repair.relocate(
        p, t, r, None, dict(target=target, passes=1, max_moves=limit, **cfg["smoothing"]), tags=tags
    )
    return (
        moved,
        t,
        r,
        ids,
        log["accepted_moves"],
        dict(
            moved_nodes=np.flatnonzero((p != moved).any(axis=1)).tolist(),
            attempts=log["attempted_moves"],
        ),
    )


def improve(points, cells, regions, tags, config):
    """Return arrays with immutable exterior and exact material interface geometry."""
    cfg = settings(config)
    p, t, r, labels = map(np.asarray, (points, cells, regions, tags))
    a = analyze(p, t, r)
    if labels.shape != (len(a.faces),) or labels.dtype.kind not in "iu" or np.any(labels <= 0):
        raise ValueError("expected one boundary tag per oriented face")
    p, t, r = p.astype(float), t.astype(np.int64), r.copy()
    if len(t) > 50000 and "collapse" in cfg["operations"]:
        raise ValueError("edge collapse supports up to 50000 tetrahedra")
    base = a
    origin = np.arange(len(p))
    boundary = _boundary(a, r, origin, labels)
    lookup = {tuple(sorted(face)): v[2] for face, v in boundary.items()}
    events = []
    counts = Counter()
    for step in range(cfg["passes"]):
        changed = False
        for op in cfg["operations"]:
            if a.mean_ratio.min() >= cfg["target"]:
                break
            if op == "collapse" and len(t) > 50000:
                raise ValueError("tetrahedral collapse budget exceeded after insertion")
            x, c, m, ids, edits, log = _stage(op, p, t, r, a, labels, cfg)
            info = dict(
                iteration=step + 1,
                stage=op,
                proposed=edits,
                accepted=0,
                min_before=float(a.mean_ratio.min()),
                min_after=float(a.mean_ratio.min()),
            )
            events.append(info)
            if not edits:
                continue
            new = analyze(x, c, m)
            lineage = np.full(len(x), -1, dtype=int)
            valid = ids >= 0
            lineage[valid] = origin[ids[valid]]
            exterior = np.unique(new.faces)
            if np.any(lineage[exterior] < 0) or not np.array_equal(
                x[exterior], np.asarray(points)[lineage[exterior]]
            ):
                raise ValueError("improve moved a protected surface")
            try:
                mark = np.array([lookup[tuple(sorted(f))] for f in lineage[new.faces].tolist()])
            except KeyError as exc:
                raise ValueError("improve introduced an unmarked face") from exc
            if _boundary(new, m, lineage, mark) != boundary:
                raise ValueError("improve changed a boundary tag, owner or winding")
            if not _regional_ok(a.report, new.report) or not _regional_ok(base.report, new.report):
                info["rejected"] = "regional volume or quality"
                continue
            info.update(accepted=edits, operations=log, min_after=float(new.mean_ratio.min()))
            counts[op] += edits
            changed = True
            p, t, r, labels, a, origin = x, c, m, mark, new, lineage
        if not changed:
            break
    report = dict(
        settings=cfg,
        stages=events,
        edits={k: counts[k] for k in cfg["operations"]},
        before=base.report["regions"],
        after=a.report["regions"],
        target_reached=bool(a.mean_ratio.min() >= cfg["target"]),
    )
    if cfg.get("require_target") and not report["target_reached"]:
        raise ValueError(
            f"Tet4 minimum Mean Ratio {a.mean_ratio.min():.6g} below requested target {cfg['target']:.6g}"
        )
    return (p, t, r, a, labels), report
