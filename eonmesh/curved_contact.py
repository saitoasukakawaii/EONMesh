"""Separation of conforming linear and quadratic triangle traces.

Control hulls bound every point, including between interpolation nodes.
Only strict inequalities count. A failure can be genuine contact, insufficient
separation relative to roundoff or exhaustion of the subdivision budget.
"""

import numpy as np

from .schema import keys
from .spatial_order import box_pairs
from .swept_contact import _directions, _unit

_EDGES = np.array([[0, 1], [1, 2], [2, 0]])
_INDEX = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])
_CHILD = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])
_EPS = 1024 * np.finfo(float).eps
_BATCH = 2048


class CurvedContactError(ValueError):
    def __init__(self, ids, depth):
        self.triangles = tuple(sorted(int(i) for i in ids))
        self.depth = depth
        why = "singular or unresolved" if len(ids) == 1 else "contact or unresolved separation"
        super().__init__(f"curved surface {why} for faces {self.triangles} at depth {depth}")


def settings(options):
    cfg = dict(max_depth=14, max_pairs=3_000_000, max_tests=8_000_000)
    keys(options, (), cfg)
    cfg.update(options)
    for k, lo, hi in (
        ("max_depth", 0, 22),
        ("max_pairs", 1, 100_000_000),
        ("max_tests", 1, 300_000_000),
    ):
        if type(cfg[k]) is not int or not lo <= cfg[k] <= hi:
            raise ValueError("invalid curved surface limit " + k)
    return cfg


def _controls(points, faces, midsides):
    p, f, m = map(np.asarray, (points, faces, midsides))
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(p)
        or m.shape != (len(f), 3, 3)
        or any(x.dtype.kind not in "fiu" or not np.isfinite(x).all() for x in (p, m))
    ):
        raise ValueError("invalid curved triangle complex")
    f = f.astype(np.intp, copy=False)
    ids = np.sort(f, axis=1)
    if np.any(np.diff(ids, axis=1) == 0) or len(np.unique(ids, axis=0)) != len(f):
        raise ValueError("repeated corner or duplicate curved face")
    edges = np.sort(f[:, _EDGES].reshape(-1, 2), axis=1)
    order = np.lexsort(edges.T)
    same = np.all(edges[order[1:]] == edges[order[:-1]], axis=1)
    flat = m.reshape(-1, 3)
    if not np.array_equal(flat[order[1:][same]], flat[order[:-1][same]]):
        raise ValueError("curved surface has inconsistent shared midsides")
    c = np.concatenate((p[f], m), axis=1).astype(float, copy=False)
    if not np.isfinite(c).all():
        raise ValueError("nonfinite curved coordinates")
    c = np.ldexp(c, -int(np.frexp(np.abs(c).max())[1]))
    c -= c[0, 0].copy()
    c = np.ldexp(c, -int(np.frexp(np.abs(c).max())[1]))
    c[:, 3:] = 2 * c[:, 3:] - 0.5 * (c[:, :3] + c[:, [1, 2, 0]])
    return c, f


def _restriction():
    """Quadratic blossom evaluated at each pair of child corners."""
    v = np.vstack([np.eye(3), np.eye(3)[_EDGES].mean(axis=1)])[_CHILD]
    s = np.vstack([np.column_stack([np.arange(3)] * 2), _EDGES])
    a, b = v[:, s[:, 0]], v[:, s[:, 1]]
    i, j = _EDGES.T
    return np.concatenate([a * b, a[:, :, i] * b[:, :, j] + a[:, :, j] * b[:, :, i]], axis=2)


_RESTRICT = _restriction().reshape(24, 6)


def _children(c):
    return (_RESTRICT @ c).reshape(-1, 4, 6, 3)


def _positive(v, tol):
    """Search for a strict separating axis, checking all unscaled vectors.

    For difficult cones, accumulate the worst projected unit vectors. An
    optimal separating cap of this subset touches up to three of them. This
    direction search need not be complete as failed patches subdivide.
    """
    unit = _unit(v)
    axis = _unit(unit.sum(axis=1))
    passed = np.zeros(len(v), dtype=bool)
    ids = np.arange(len(v))
    active = np.empty((len(v), 0, 3))
    for k in range(9):
        good = np.all(np.einsum("nvi,ni->nv", v[ids], axis) > tol[ids, None], axis=1)
        passed[ids[good]] = True
        if good.all() or k == 8:
            break
        ids = ids[~good]
        rays = unit[ids]
        worst = np.einsum("nvi,ni->nv", rays, axis[~good]).argmin(axis=1)
        active = np.concatenate((active[~good], rays[np.arange(len(ids)), worst, None]), axis=1)
        if k < 2:
            axis = _unit(active.sum(axis=1))
        else:
            choices = _directions(active)
            score = (active @ choices.transpose(0, 2, 1)).min(axis=1)
            axis = choices[np.arange(len(ids)), score.argmax(axis=1)]
    return passed


def _tolerance(*args):
    length = np.maximum.reduce([np.abs(x).max(axis=(1, 2)) for x in args])
    return _EPS * (length + _EPS)


def _regular(c):
    # Dq is affine. Dq((x+y)/2) (x-y) == q(x)-q(y) so immersion on
    # the entire parameter triangle implies injectivity of this patch.
    base = c[:, [0, 3, 5]]
    a, b = c[:, [3, 1, 4]] - base, c[:, [5, 4, 2]] - base
    i, j = _EDGES.T
    mixed = 0.5 * (np.cross(a[:, i], b[:, j]) + np.cross(a[:, j], b[:, i]))
    return _positive(np.concatenate((np.cross(a, b), mixed), axis=1), _tolerance(a, b))


def _separate(a, b, shared):
    if shared == 0:
        rays = (a[:, :, None] - b[:, None]).reshape(-1, 36, 3)
    elif shared == 1:
        rays = np.concatenate([a[:, 1:] - a[:, :1], b[:, :1] - b[:, 1:]], axis=1)
    else:
        # Both patches start with the same quadratic edge E. Each point
        # is between E(s) and the convex hull of its three off-edge controls.
        # The secant E(t)-E(s) is parallel to E'((s+t)/2). Cross products
        # with that tangent cancel the secant, including for a curved edge.
        e = a[:, [0, 3, 1]]
        tangents = np.diff(e, axis=1)
        off = [2, 4, 5]
        rays = np.concatenate(
            (a[:, off, None] - e[:, None], e[:, None] - b[:, off, None]), axis=1
        ).reshape(-1, 18, 3)
        cross = np.cross(tangents[:, :, None], rays[:, None]).reshape(-1, 36, 3)
        return _positive(cross, _tolerance(tangents, rays))
    return _positive(rays, np.full(len(a), _EPS))


def _permute(c, order):
    i, j = _EDGES.T
    idx = np.column_stack([order, _INDEX[order[:, i], order[:, j]]])
    return c[np.arange(len(c))[:, None], idx]


def _groups(a, b, left, right):
    """Orient control nets by common topological IDs, never by distance."""
    common = left[:, :, None] == right[:, None, :]
    size = common.sum(axis=(1, 2))
    for shared in (0, 1, 2):
        rows = np.flatnonzero(size == shared)
        if not len(rows):
            continue
        if not shared:
            yield shared, rows, a[rows], b[rows]
            continue
        eq = common[rows]
        first = np.argsort(~eq.any(axis=2), axis=1, kind="stable")
        ranks = np.where(eq.any(axis=1), eq.argmax(axis=1), 3)
        second = np.argsort(ranks, axis=1, kind="stable")
        yield shared, rows, _permute(a[rows], first), _permute(b[rows], second)
    if np.any(size > 2):
        raise ValueError("duplicate curved face during subdivision")


def _overlap(a, b, shared):
    """Cull disjoint child hull boxes. Child IDs are local to each pair."""
    a, b = _children(a), _children(b)
    apart = np.any(
        (a.max(axis=2)[:, :, None] + _EPS < b.min(axis=2)[:, None])
        | (b.max(axis=2)[:, None] + _EPS < a.min(axis=2)[:, :, None]),
        axis=3,
    )
    owner, ia, ib = np.nonzero(~apart)
    mapping = np.arange(6) + 6
    mapping[:shared] = np.arange(shared)
    if shared == 2:
        mapping[3] = 3
    return owner, a[owner, ia], b[owner, ib], _CHILD[ia], mapping[_CHILD[ib]]


def check_surface(points, faces, midsides, **options):
    """Check a unique physical trace, with midsides in order 01, 12, 20.

    Give straight sides their chord midpoints. A pass permits coincidence
    only on shared topological simplices. This floating-point surface test
    does not check containment of entirely disconnected volumes.
    """
    cfg = settings(options)
    controls, f = _controls(points, faces, midsides)
    report = dict(
        faces=len(f),
        candidate_pairs=0,
        shared_vertex=0,
        shared_edge=0,
        patch_tests=0,
        pair_tests=0,
        deepest_subdivision=0,
        settings=cfg,
        exact_arithmetic_certificate=False,
    )

    def charge(kind, count, depth):
        report[kind] += count
        report["deepest_subdivision"] = max(report["deepest_subdivision"], depth)
        if report["patch_tests"] + report["pair_tests"] > cfg["max_tests"]:
            raise ValueError("curved surface test budget exceeded")

    def unresolved(passed, ids, depth):
        todo = np.flatnonzero(~passed)
        if len(todo) and depth >= cfg["max_depth"]:
            raise CurvedContactError(ids[todo[0]], depth)
        return todo

    def patch(x, ids, depth):
        charge("patch_tests", len(ids), depth)
        todo = unresolved(_regular(x), ids, depth)
        for k in range(0, len(todo), _BATCH // 4):
            rows = todo[k : k + _BATCH // 4]
            patch(_children(x[rows]).reshape(-1, 6, 3), np.repeat(ids[rows], 4, axis=0), depth + 1)

    def pairs(ids, x, y, left, right, depth):
        charge("pair_tests", len(ids), depth)
        for shared, rows, a, b in _groups(x, y, left, right):
            if depth == 0 and shared:
                report["shared_vertex" if shared == 1 else "shared_edge"] += len(rows)
            todo = unresolved(_separate(a, b, shared), ids[rows], depth)
            for k in range(0, len(todo), _BATCH // 16):
                subset = todo[k : k + _BATCH // 16]
                parent, *children = _overlap(a[subset], b[subset], shared)
                if len(parent):
                    pairs(ids[rows[subset[parent]]], *children, depth + 1)

    for start in range(0, len(f), _BATCH):
        ids = np.arange(start, min(start + _BATCH, len(f)))
        patch(controls[ids], ids[:, None], 0)
    low, high = controls.min(axis=1)[:, None], controls.max(axis=1)[:, None]
    for ids in box_pairs(
        low, high, cfg["max_pairs"], padding=_EPS, batch=_BATCH, context="curved surface"
    ):
        report["candidate_pairs"] += len(ids)
        if report["candidate_pairs"] > cfg["max_pairs"]:
            raise ValueError("curved surface candidate budget exceeded")
        i, j = ids.T
        pairs(ids, controls[i], controls[j], f[i], f[j], 0)
    return report
