"""Choose interior Tet4 bisections that actually cut under-resolved wall chords."""

from fractions import Fraction

import numpy as np

from . import gap_resolution
from .lumen_path import _dot
from .quality import _metrics, analyze
from .schema import keys, number
from .tet_subdivision import _EDGES, _batch, _graph, _labels, _trace


def settings(raw):
    keys(raw, ("method", "measurement"), ("min_mean_ratio", "max_cells", "max_batches"))
    cfg = dict(min_mean_ratio=0.0, max_cells=1_000_000, max_batches=32)
    cfg.update(raw)
    cfg["measurement"] = gap_resolution.settings(raw["measurement"])
    floor = number(cfg["min_mean_ratio"], "min_mean_ratio", positive=False)
    if (
        cfg["method"] != "gap"
        or not 0 <= floor <= 1
        or type(cfg["max_cells"]) is not int
        or not 1 <= cfg["max_cells"] <= 5_000_000
        or type(cfg["max_batches"]) is not int
        or not 1 <= cfg["max_batches"] <= 2048
    ):
        raise ValueError("invalid gap refinement controls")
    return cfg


def _cuts(planes, start, end, lo, hi):
    """The plane of a split of edge ij is lambda_i = lambda_j.

    Each unnormalized barycentric coordinate equals its oriented plane
    residual, with the same positive denominator for all four vertices.
    """
    a = [offset - _dot(n, start) for n, offset, _ in planes]
    b = [offset - _dot(n, end) for n, offset, _ in planes]
    for k, (i, j) in enumerate(_EDGES):
        x, y = a[i] - a[j], b[i] - b[j]
        if x != y:
            t = Fraction(x, x - y)
            if lo < t < hi:
                yield k, t


def _scores(p, t, channels, boundary, index, cfg):
    """Prefer edges reducing the sum of squared fractions of real wall chords."""
    scores = {}
    failing = total = 0
    minimum = None
    maximum = 0.0
    for _, _, _, pieces, tested, (start, end, cache, _) in gap_resolution._survey(
        p, t, channels, boundary, cfg
    ):
        for piece in pieces:
            width = piece[-1][1] - piece[0][0]
            total += 1
            minimum = len(piece) if minimum is None else min(minimum, len(piece))
            fractions = [(hi - lo) / width for lo, hi, *_ in piece]
            maximum = max(maximum, float(max(fractions)))
            wide = max(fractions) > cfg["max_span_fraction"]
            if not wide and len(piece) >= cfg["min_spans"]:
                continue
            failing += 1
            for (lo, hi, owners, _), share in zip(piece, fractions):
                if wide and share <= cfg["max_span_fraction"]:
                    continue
                # On a shared face all owners have the same nonzero coordinates.
                cid = owners[0]
                for slot, s in _cuts(cache[cid], start, end, lo, hi):
                    e = int(index[cid, slot])
                    gain = float(2 * (s - lo) * (hi - s) / (width * width))
                    if gain > 0:
                        scores[e] = scores.get(e, 0.0) + gain
    return scores, dict(
        chords=total,
        failed_chords=failing,
        min_spans=minimum,
        max_span_fraction=maximum,
        candidate_pairs=tested,
    )


def _select(p, t, edges, index, scores, locked, cfg):
    """Test both children of every incident cell before committing a whole star."""
    candidates = np.zeros(len(edges), bool)
    for e in scores:
        if tuple(edges[e]) not in locked:
            candidates[e] = True
    cell, slot = np.nonzero(candidates[index])
    chosen = np.zeros(len(edges), bool)
    if not len(cell):
        return chosen
    star = index[cell, slot]
    order = np.argsort(star, kind="stable")
    ids, first, counts = np.unique(star[order], return_index=True, return_counts=True)
    mid = np.full(len(edges), -1, dtype=np.int64)
    mid[ids] = len(p) + np.arange(len(ids))
    trial = np.vstack((p, p[edges[ids]].mean(axis=1)))
    a, b = t[cell].copy(), t[cell].copy()
    rows = np.arange(len(cell))
    a[rows, _EDGES[slot, 0]] = mid[star]
    b[rows, _EDGES[slot, 1]] = mid[star]
    q = np.minimum(_metrics(trial, a)[1], _metrics(trial, b)[1])
    quality = np.minimum.reduceat(q[order], first)
    gain = np.array([scores[int(i)] for i in ids]) / counts
    used = np.zeros(len(t), bool)
    room = cfg["max_cells"] - len(t)
    for k in np.lexsort((ids, -quality, -gain)):
        if quality[k] < cfg["min_mean_ratio"] or counts[k] > room:
            continue
        incident = cell[order[first[k] : first[k] + counts[k]]]
        if used[incident].any():
            continue
        chosen[ids[k]] = True
        used[incident] = True
        room -= int(counts[k])
    return chosen


def refine(p, t, r, a, tags, channels, options):
    cfg = settings(options)
    floor = cfg["min_mean_ratio"]
    if len(t) > cfg["max_cells"] or a.mean_ratio.min() < floor:
        raise ValueError("source violates gap refinement cell or quality limits")
    boundary = gap_resolution.wall_boundary(r, a, tags)
    # No bisection of an exterior or material face. Solid cells remain intact.
    locked = {
        tuple(sorted((u, v))) for x, y, z in a.faces.tolist() for u, v in ((x, y), (y, z), (z, x))
    }
    initial = a.volumes
    roots = np.arange(len(t))
    stages = []
    parents = []
    selected = np.zeros(len(t), bool)
    surveys = []
    while True:
        edges, index, length = _graph(p, t)
        gains, summary = _scores(p, t, channels[roots], boundary, index, cfg["measurement"])
        surveys.append(summary)
        if not summary["failed_chords"]:
            break
        if len(stages) >= cfg["max_batches"]:
            raise ValueError("gap refinement exceeded max_batches")
        marked = _select(p, t, edges, index, gains, locked, cfg)
        if not marked.any():
            raise ValueError("no admissible interior chord cut within quality and cell limits")
        active = marked[index].sum(axis=1)
        if active.max() > 1 or np.any(active[channels[roots] == 0]):
            raise ValueError("gap refinement must select disjoint fluid stars")
        selected[roots[active > 0]] = True
        x, c, parent, verts, mid, row = _batch(p, t, edges, index, marked, cfg["max_cells"])
        m = r[parent]
        b = analyze(x, c, m, min_mean_ratio=floor)
        labels = _labels(b, m, _trace(a, r, tags, mid))
        if len(b.faces) != len(a.faces) or any(tuple(edge) in locked for edge in mid):
            raise ValueError("gap refinement changed a physical face")
        parents.append(verts)
        roots = roots[parent]
        stages.append(dict(**row, cells=len(c), min_quality=float(b.mean_ratio.min())))
        p, t, r, a, tags = x, c, m, b, labels
    if not np.allclose(np.bincount(roots, weights=a.volumes), initial, rtol=2e-11, atol=0):
        raise ValueError("gap refinement changed a parent volume")
    history = dict(
        cell_parent=roots,
        node_parents=np.vstack(parents) if parents else np.empty((0, 4), dtype=np.int64),
    )
    report = dict(
        settings=cfg,
        stages=stages,
        source_cells=len(initial),
        target_cells=len(t),
        surveys=surveys,
        flagged_cells=int(selected.sum()),
        remaining_above_target=0,
        min_quality=float(a.mean_ratio.min()),
        max_edge_m=float(length.max()),
    )
    return (p, t, r, a, tags), history, report
