"""Certify separation throughout affine motion of a conforming triangle complex.

A successful test uses a strict inequality on every control vector of a
linear or quadratic Bernstein curve. Candidate directions may be inexact.
They only count if the whole time interval passes, including its endpoints.
"""

from itertools import combinations

import numpy as np

from .schema import keys
from .spatial_order import morton

# Coordinates are scaled by a power of two. Keep a roundoff allowance through
# subdivision, including when the whole surface undergoes large translation.
_EPS = 256 * np.finfo(float).eps
_BATCH = 4096


class SweptContactError(ValueError):
    """Separation could not be established for these faces and segment fractions."""

    def __init__(self, context, indices, interval):
        self.triangles = tuple(sorted(int(i) for i in indices))
        self.interval = interval
        what = "possible collapse" if len(indices) == 1 else "contact or unresolved separation"
        lower, upper = interval
        super().__init__(
            f"{context}: {what} for triangles {self.triangles} "
            f"at segment fraction [{lower:.12g}, {upper:.12g}]"
        )


def settings(options):
    cfg = dict(max_depth=24, max_pairs=3_000_000, max_tests=8_000_000)
    keys(options, (), cfg)
    cfg.update(options)
    for key, lower, upper in (
        ("max_depth", 0, 36),
        ("max_pairs", 1, 100_000_000),
        ("max_tests", 1, 300_000_000),
    ):
        value = cfg[key]
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError("invalid swept contact limit " + key)
    return cfg


def _input(start, end, faces):
    x, y, f = map(np.asarray, (start, end, faces))
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or y.shape != x.shape
        or any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in (x, y))
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(x)
    ):
        raise ValueError("invalid swept triangle complex")
    f = f.astype(np.intp, copy=False)
    order = np.sort(f, axis=1)
    if np.any(order[:, 1:] == order[:, :-1]):
        raise ValueError("repeated vertex in swept triangle")
    order = order[np.lexsort(order.T)]
    if np.any(np.all(order[1:] == order[:-1], axis=1)):
        raise ValueError("duplicate swept triangle")
    ids, local = np.unique(f.ravel(), return_inverse=True)
    coords = np.array([x[ids], y[ids]], dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError("nonfinite swept triangle coordinates")
    coords = np.ldexp(coords, -int(np.frexp(np.abs(coords).max())[1]))
    # A separate translation at either endpoint is affine in time.
    coords -= coords[:, :1].copy()
    coords = np.ldexp(coords, -int(np.frexp(np.abs(coords).max())[1]))
    return coords, local.reshape(f.shape)


def _candidates(coords, faces, limit):
    """Morton-ordered binary boxes at both endpoints, traversed in bounded batches."""
    low = np.stack([x[faces].min(axis=1) for x in coords], axis=1)
    high = np.stack([x[faces].max(axis=1) for x in coords], axis=1)
    centers = (low + high).mean(axis=1) * 0.5
    order = np.argsort(morton(centers, centers.min(axis=0), centers.max(axis=0)), kind="stable")
    levels = [(low[order], high[order])]
    while len(levels[-1][0]) > 1:
        lo, hi = levels[-1]
        first = np.arange(0, len(lo), 2)
        last = np.minimum(first + 1, len(lo) - 1)
        levels.append((np.minimum(lo[first], lo[last]), np.maximum(hi[first], hi[last])))

    remaining = 64 * len(faces) + 32 * limit

    def descend(level, a, b):
        nonlocal remaining
        if level == 0:
            yield np.column_stack((order[a], order[b]))
            return
        lo, hi = levels[level - 1]
        i = (2 * a[:, None] + [0, 0, 1, 1]).ravel()
        j = (2 * b[:, None] + [0, 1, 0, 1]).ravel()
        valid = (j < len(lo)) & ((i < j) if level == 1 else (i <= j))
        i, j = i[valid], j[valid]
        remaining -= len(i)
        if remaining < 0:
            raise ValueError("swept contact box traversal budget exceeded")
        # The same strict order on an axis at BOTH ends separates every
        # vertex pair for the entire interval. Opposite orders allow a crossing.
        apart = np.any(
            np.all(hi[i] + _EPS < lo[j], axis=1) | np.all(hi[j] + _EPS < lo[i], axis=1),
            axis=1,
        )
        i, j = i[~apart], j[~apart]
        for k in range(0, len(i), _BATCH):
            yield from descend(level - 1, i[k : k + _BATCH], j[k : k + _BATCH])

    if len(faces) > 1:
        yield from descend(len(levels) - 1, np.array([0]), np.array([0]))


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > 0)


def _directions(v):
    """Candidate normals of separating planes through the origin in R^3.

    For static vectors in an open hemisphere, the nearest point of their
    normalized convex hull lies on a vertex, edge or triangle. A vertex
    alone can minimize only if all unit directions coincide. Test positive
    and negative plane normals for triples. This is only a direction search.
    """
    n = v.shape[1]
    i, j = np.array(list(combinations(range(n), 2))).T
    bisectors = v[:, i] + v[:, j]
    i, j, k = np.array(list(combinations(range(n), 3))).T
    normals = np.cross(v[:, j] - v[:, i], v[:, k] - v[:, i])
    return _unit(np.concatenate([bisectors, normals, -normals], axis=1))


def _linear(v, terminal):
    """Certify simultaneous positive projection of all linear differences."""
    n = len(v)
    mid = _unit(v[:, 0] + v[:, 1])
    v = v.reshape(n, -1, 3)
    axis = _unit(mid.sum(axis=1))
    ok = np.all(np.einsum("nvi,ni->nv", v, axis) > _EPS, axis=1)
    remaining = np.flatnonzero(~ok)
    # A disjoint pair has nine differences and up to 204 fallback axes.
    for k in range(0, len(remaining), 256):
        rows = remaining[k : k + 256]
        projection = v[rows] @ _directions(mid[rows]).transpose(0, 2, 1)
        ok[rows] = np.any(np.all(projection > _EPS, axis=1), axis=1)
    if terminal and not ok.all():
        # At the depth limit try the entire endpoint hull. Close passes can
        # need a plane quite different from any midpoint candidate.
        remaining = np.flatnonzero(~ok)
        for k in range(0, len(remaining), 24):
            rows = remaining[k : k + 24]
            projection = v[rows] @ _directions(_unit(v[rows])).transpose(0, 2, 1)
            ok[rows] = np.any(np.all(projection > _EPS, axis=1), axis=1)
            if not ok[rows].all():
                break
    return ok


def _quadratic(edge, rays):
    """Separate cross products of affine edges and rays by Bernstein bounds."""
    e0, e1 = edge[:, :1], edge[:, 1:]
    u0, u1 = rays[:, 0], rays[:, 1]
    a, b = np.cross(e0, u0), np.cross(e1, u1)
    mixed = 0.5 * (np.cross(e0, u1) + np.cross(e1, u0))
    coeff = np.concatenate([a, mixed, b], axis=1)
    axis = _unit(_unit(a + 2 * mixed + b).sum(axis=1))
    size = np.maximum(np.abs(edge).max(axis=(1, 2)), np.abs(rays).max(axis=(1, 2, 3)))
    tolerance = _EPS * (size + _EPS)
    return np.all(np.einsum("nvi,ni->nv", coeff, axis) > tolerance[:, None], axis=1)


def _separate(x, terminal):
    # Number of distinct vertices identifies the simplex shared by the faces.
    n = x.shape[2]
    if n == 6:
        delta = x[:, :, :3, None] - x[:, :, None, 3:]
        return _linear(delta.reshape(len(x), 2, 9, 3), terminal)
    if n == 5:
        # A plane through the shared vertex strictly separates both cones.
        return _linear(
            np.concatenate([x[:, :, 1:3] - x[:, :, :1], x[:, :, :1] - x[:, :, 3:]], axis=2),
            terminal,
        )
    # For a shared edge, a point off the edge cannot belong to both triangles
    # when the two apex rays have strictly opposite signs around the edge.
    # With a single triangle require its oriented area vector to stay nonzero.
    edge = x[:, :, 1] - x[:, :, 0]
    rays = x[:, :, 2:] - x[:, :, :1]
    if n == 4:
        rays[:, :, 1] *= -1
    return _quadratic(edge, rays)


def _classify(faces, pairs):
    """Group pairs and place shared vertices first, without changing face IDs."""
    a, b = faces[pairs[:, 0]], faces[pairs[:, 1]]
    common = a[:, :, None] == b[:, None, :]
    size = common.sum(axis=(1, 2))
    for shared in (0, 1, 2):
        select = size == shared
        if not select.any():
            continue
        left, right = a[select], b[select]
        if shared:
            fixed = common[select]
            ids = np.column_stack(
                (
                    left[fixed.any(axis=2)].reshape(-1, shared),
                    left[~fixed.any(axis=2)].reshape(-1, 3 - shared),
                    right[~fixed.any(axis=1)].reshape(-1, 3 - shared),
                )
            )
        else:
            ids = np.column_stack((left, right))
        yield shared, pairs[select], ids


def check_swept(start, end, faces, context="moving surface", **options):
    """Certify continuous separation for linear vertex paths or raise ValueError.

    Shared edge/vertex contact is allowed only on the common simplex. Each
    physical interface must occur once and use the same global vertex IDs.
    Fractions refer to this segment. An unresolved interval is not necessarily
    the earliest contact or a proof of intersection.
    """
    cfg = settings(options)
    coords, f = _input(start, end, faces)
    result = dict(
        triangles=len(f),
        candidate_pairs=0,
        shared_vertex=0,
        shared_edge=0,
        interval_tests=0,
        deepest_subdivision=0,
    )

    def visit(ids, x, lo=0.0, hi=1.0, depth=0):
        result["interval_tests"] += len(ids)
        if result["interval_tests"] > cfg["max_tests"]:
            raise ValueError(f"{context}: swept contact interval budget exceeded")
        result["deepest_subdivision"] = max(result["deepest_subdivision"], depth)
        failed = ~_separate(x, depth >= cfg["max_depth"])
        if not failed.any():
            return
        if depth >= cfg["max_depth"]:
            raise SweptContactError(context, ids[failed.argmax()], (lo, hi))
        ids, a, b = ids[failed], x[failed, 0], x[failed, 1]
        middle = (a + b) * 0.5
        mid = (lo + hi) * 0.5
        visit(ids, np.stack([a, middle], axis=1), lo, mid, depth + 1)
        visit(ids, np.stack([middle, b], axis=1), mid, hi, depth + 1)

    for k in range(0, len(f), _BATCH):
        section = f[k : k + _BATCH]
        single = np.arange(k, k + len(section))[:, None]
        visit(single, coords[:, section].swapaxes(0, 1))
    for pairs in _candidates(coords, f, cfg["max_pairs"]):
        result["candidate_pairs"] += len(pairs)
        if result["candidate_pairs"] > cfg["max_pairs"]:
            raise ValueError(f"{context}: swept contact pair budget exceeded")
        for shared, ids, vertices in _classify(f, pairs):
            if shared:
                key = "shared_vertex" if shared == 1 else "shared_edge"
                result[key] += len(ids)
            visit(ids, coords[:, vertices].swapaxes(0, 1))
    return result
