"""Remove a closed interior Tet4 edge by triangulating its link polygon."""

from itertools import combinations

import numpy as np

from .cavity import admissible
from .quality import _metrics
from .tet_star import edge_sets


def _cycle(p, edge, old):
    """Return a simple link with positive orientation around the original edge."""
    a, b = edge
    z = p[b] - p[a]
    z = z / np.linalg.norm(z)
    adj = {}
    for cell in old.tolist():
        pair = sorted(set(cell) - set(edge))
        if len(pair) != 2:
            return None
        u, v = pair
        if np.cross(p[u] - p[a], p[v] - p[a]) @ z < 0:
            u, v = v, u
        if u in adj:
            return None
        adj[u] = v
    start = min(adj)
    ring = [start]
    while len(ring) < len(old):
        v = adj.get(ring[-1])
        if v is None or v in ring:
            return None
        ring.append(v)
    if adj.get(ring[-1]) != start:
        return None
    # Reject self-overlap and multiple winding in the orthogonal projection.
    x = p[ring] - p[a]
    x -= (x @ z)[:, None] * z
    y = np.roll(x, -1, axis=0)
    angles = np.arctan2(np.cross(x, y) @ z, np.einsum("ij,ij->i", x, y))
    if np.any(angles <= 0) or abs(angles.sum() - 2 * np.pi) > 1e-9:
        return None
    return ring


def _options(p, edge, ring, edges):
    """One positively oriented tetrahedron to either side of each candidate triangle."""
    a, b = edge
    n = len(ring)
    allowed = {
        (i, j)
        for i, j in combinations(range(n), 2)
        if j - i in (1, n - 1) or tuple(sorted((ring[i], ring[j]))) not in edges
    }
    keys = [s for s in combinations(range(n), 3) if all(x in allowed for x in combinations(s, 2))]
    if not keys:
        return {}
    tri = np.asarray(ring)[np.asarray(keys)]
    t = np.empty((len(keys), 2, 4), dtype=int)
    t[:, 0, :3] = tri
    t[:, 1, :3] = tri[:, [0, 2, 1]]
    t[:, :, 3] = [b, a]
    x = p[t]
    u, v, w = (x[:, :, 1:] - x[:, :, :1]).transpose(2, 0, 1, 3)
    jac = np.einsum("ijk,ijk->ij", np.cross(u, v), w)
    span = np.ptp(x, axis=2).max(axis=2)
    valid = np.flatnonzero((jac > 1e-12 * span**3).all(axis=1))
    if not len(valid):
        return {}
    score = _metrics(p, t[valid].reshape(-1, 4))[1].reshape(-1, 2)
    return {
        keys[k]: (float(s.min()), float(s.sum()), t[k]) for k, s in zip(valid, score, strict=True)
    }


def _best(n, choices, threshold):
    """Maximize the quality sum over triangulations satisfying the worst-cell bound."""
    table = {(i, i + 1): (0.0, []) for i in range(n - 1)}
    for step in range(2, n):
        for i in range(n - step):
            j = i + step
            best = None
            for k in range(i + 1, j):
                item = choices.get((i, k, j))
                if item is None or item[0] < threshold:
                    continue
                left, right = table.get((i, k)), table.get((k, j))
                if left is None or right is None:
                    continue
                weight = left[0] + right[0] + item[1]
                if best is None or weight > best[0]:
                    best = (weight, [*left[1], *right[1], item[2]])
            if best is not None:
                table[i, j] = best
    return table.get((0, n - 1))


def replace(p, edge, old, edges, floor):
    if not 4 <= len(old) <= 12:
        return None
    ring = _cycle(p, edge, old)
    if ring is None:
        return None
    choices = _options(p, edge, ring, edges)
    quality = _metrics(p, old)[1]
    values = sorted(
        {
            score
            for score, _, _ in choices.values()
            if score >= floor and score > quality.min() + 1e-12
        }
    )
    lo, hi = 0, len(values)
    best = None
    # Feasibility of attaining both the old average and a specified minimum
    # is monotone. Search the finite set of possible bottleneck scores.
    while lo < hi:
        k = (lo + hi) // 2
        candidate = _best(len(ring), choices, values[k])
        if candidate is None or candidate[0] < 2 * (len(old) - 2) * (quality.mean() - 1.0e-12):
            hi = k
        else:
            best = candidate
            lo = k + 1
    if best is None:
        return None
    cells = np.vstack(best[1])
    gain = admissible(p, old, cells, floor)
    if gain is None:
        return None
    return gain, cells


def improve(p, t, r, a, cfg):
    candidates = np.flatnonzero(a.mean_ratio < cfg["target"])
    poor = candidates[np.argsort(a.mean_ratio[candidates], kind="stable")[: cfg["search"]]]
    locked = set.union(*edge_sets(a))
    stars = {
        e: [] for row in t[poor].tolist() for e in combinations(sorted(row), 2) if e not in locked
    }
    edges = set()
    for i, row in enumerate(t.tolist()):
        for edge in combinations(sorted(row), 2):
            edges.add(edge)
            if edge in stars:
                stars[edge].append(i)
    trials = []
    for edge, ids in stars.items():
        if not 4 <= len(ids) <= 12 or not np.all(r[ids] == r[ids[0]]):
            continue
        result = replace(p, edge, t[ids], edges, cfg["floor"])
        if result is not None:
            trials.append((-result[0], edge, ids, result[1]))
    used = set()
    keep = np.ones(len(t), bool)
    blocks = []
    labels = []
    log = []
    for neg, edge, ids, new in sorted(trials, key=lambda row: row[:2]):
        verts = set(t[ids].ravel())
        if verts & used:
            continue
        used.update(verts)
        keep[ids] = False
        blocks.append(new)
        labels.append(np.full(len(new), r[ids[0]], dtype=r.dtype))
        log.append(
            dict(
                kind="ring",
                edge=list(edge),
                old_cells=t[ids].tolist(),
                new_cells=new.tolist(),
                region=int(r[ids[0]]),
                min_gain=float(-neg),
            )
        )
        if len(log) >= cfg["max_edits"]:
            break
    if not log:
        return t, r, log
    return np.vstack([t[keep], *blocks]), np.concatenate([r[keep], *labels]), log
