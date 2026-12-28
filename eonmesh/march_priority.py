"""Advance one vertex of every incident front triangle at each event."""

from itertools import permutations

import numpy as np

from . import wall_spacing
from .collision import check_intersections
from .domains import label_faces
from .layer_thickness import wall_targets
from .layers import fractions
from .quality import analyze
from .schema import FLUID, WALL

_ORDERS = np.array(list(permutations(range(3))))
_CODES = np.zeros(27, dtype=int)
_CODES[_ORDERS @ np.array([1, 3, 9])] = np.arange(6)


def _march(outer, inner, order):
    """Each event places the new point on the inward side, updating the active triangle."""
    current = outer.copy()
    tets = np.empty((len(outer), 3, 4), dtype=np.int64)
    ids = np.arange(len(outer))
    for k, j in enumerate(order.T):
        tip = inner[ids, j]
        tets[:, k, 0] = tip
        tets[:, k, 1:] = current
        current[ids, j] = tip
    return tets


def _table(p, outer, inner):
    scores = np.empty((len(outer), 6, 3))
    for i, order in enumerate(_ORDERS):
        cells = _march(outer, inner, np.broadcast_to(order, outer.shape))
        q = p[cells]
        a, b, c, d = q.transpose(2, 0, 1, 3)
        jac = np.einsum("ijk,ijk->ij", b - a, np.cross(c - a, d - a))
        norm = 4 * ((q - q.mean(axis=2, keepdims=True)) ** 2).sum(axis=(2, 3))
        scores[:, i] = 12.0 * np.cbrt(np.maximum(jac, 0.0) * 0.5) ** 2 / norm
    return scores


def _evaluate(rank, tri, scores):
    order = np.argsort(rank[tri], axis=1)
    return scores[np.arange(len(tri)), _CODES[order @ np.array([1, 3, 9])]]


def _priority(p, wall, outer, inner, neighbors, cfg):
    scores = _table(p, outer[wall], inner[wall])
    initial = _evaluate(np.arange(len(outer)), wall, scores)
    best = None
    n = len(outer)
    base = np.arange(n)
    # One global order, so a common advancing edge has the same diagonal.
    candidates = [base]
    if cfg["priority_passes"]:
        xyz = p[outer]
        for axis in range(3):
            keys_ = np.roll(xyz, axis, axis=1)
            key = np.lexsort(keys_.T[::-1])
            candidates.extend((key, key[::-1]))
    for ordering in candidates:
        rank = np.empty(n, dtype=float)
        rank[ordering] = base
        trial = _evaluate(rank, wall, scores)
        merit = (float(trial.min()), float(np.percentile(trial, 5)), float(trial.mean()))
        if best is None or merit > best[0]:
            best = merit, rank
    rank = best[1]
    edits = 0
    for _ in range(cfg["priority_passes"]):
        quality = _evaluate(rank, wall, scores)
        queue = np.argsort(quality.min(axis=1), kind="stable")[: cfg["search"]]
        visited = set()
        before = edits
        for v in wall[queue].ravel().tolist():
            if v in visited:
                continue
            visited.add(v)
            ids = neighbors[v]
            triangles = wall[ids]
            adjacent = np.setdiff1d(triangles, [v])
            values = np.sort(rank[adjacent])
            trials = np.r_[values[0] - 1.0, (values[1:] + values[:-1]) * 0.5, values[-1] + 1.0]
            old = quality[ids]
            key = (old.min(), old.sum())
            chosen = rank[v]
            for option in trials:
                if option in values:
                    continue
                rank[v] = option
                trial = _evaluate(rank, triangles, scores[ids])
                low, total = trial.min(), trial.sum()
                if (
                    low >= key[0]
                    and total >= key[1]
                    and (low > key[0] + 1e-12 or total > key[1] + 1e-12)
                ):
                    chosen = option
                    key = low, total
            rank[v] = chosen
            now = _evaluate(rank, triangles, scores[ids])
            if not np.array_equal(now, old):
                edits += 1
                quality[ids] = now
        if edits == before:
            break
        rank = np.argsort(np.argsort(rank, kind="stable")).astype(float)
    order = np.argsort(rank[wall], axis=1)
    actual = _evaluate(rank, wall, scores)
    if actual.min() <= 0 or actual.min() < cfg["min_mean_ratio"]:
        raise ValueError("advancing Tet4 quality below the requested minimum")
    report = dict(
        min_index_order=float(initial.min()),
        min_mean_ratio=float(actual.min()),
        mean_ratio=float(actual.mean()),
        priority_edits=edits,
    )
    cells = _march(outer[wall], inner[wall], order)
    # Emit the tetrahedra in actual global event order, independent of wall row order.
    priority = rank[np.take_along_axis(wall, order, axis=1)].ravel()
    return cells.reshape(-1, 4)[np.argsort(priority, kind="stable")], rank, report


def sweep(front, core, fluid, cfg):
    policy = front.policy
    n = policy["layers"]
    growth = policy.get("growth", 1.0)
    steps = fractions(n, growth)
    wall = fluid.faces[fluid.tags == WALL]
    ids, inv = np.unique(wall, return_inverse=True)
    local = inv.reshape(-1, 3)
    if n * len(wall) > 600000 or len(wall) > 200000:
        raise ValueError("advancing Tet4 layer budget exceeded")
    shift = core[ids] - fluid.points[ids]
    # Layout follows the insertion stage contract, from core toward the wall.
    p = np.vstack([core, *[fluid.points[ids] + f * shift for f in steps[-2::-1]]])
    rings = [len(core) + k * len(ids) + np.arange(len(ids)) for k in range(n - 1, -1, -1)] + [ids]
    skin = np.unique(fluid.faces)
    rims = [
        (*np.searchsorted(ids, skin[list(e)]), markers[0])
        for e, markers in front.edge_tags.items()
        if len(markers) == 1
    ]
    ext = {
        tuple(sorted(face)): int(tag)
        for face, tag in zip(fluid.faces.tolist(), fluid.tags, strict=True)
        if tag != WALL
    }
    ext.update({tuple(sorted(f)): WALL for f in rings[0][local].tolist()})
    neighbors = [[] for _ in ids]
    for i, f in enumerate(local.tolist()):
        for k in f:
            neighbors[k].append(i)
    cells = [fluid.cells]
    stages = []
    profiles = []
    for outer, inner in zip(rings[:-1], rings[1:], strict=True):
        t, rank, record = _priority(p, local, outer, inner, neighbors, cfg)
        cells.append(t)
        stages.append(record)
        profiles.append(np.column_stack((inner[local], outer[local])))
        for u, v, tag in rims:
            if rank[u] > rank[v]:
                u, v = v, u
            for tri in ((outer[u], outer[v], inner[u]), (inner[u], outer[v], inner[v])):
                ext[tuple(sorted(tri))] = tag
    t = np.vstack(cells)
    a = analyze(p, t, np.full(len(t), FLUID))
    labels = label_faces(a, ext)
    check_intersections(
        p,
        np.vstack([a.faces, *[row[local] for row in rings[1:]]]),
        context="anisotropic tetrahedron fronts",
    )
    _, target, _ = wall_targets(fluid.points, wall, policy, 1.0)
    first = np.ones(len(p))
    first[rings[0]] = 1000.0 * target * steps[1]
    spacing, _ = wall_spacing.audit(
        p * 1000.0,
        rings[0][local],
        np.vstack(profiles),
        n,
        first,
        growth,
        policy.get("wall_spacing", {}),
    )
    info = dict(stages=stages, wall_spacing=spacing)
    return p, t, a.faces, labels, info
