"""Deterministic spatial ordering for serial and distributed mesh operations."""

import numpy as np


def morton(points, low, high):
    """63-bit integer Morton keys, normalized on a global box."""
    span = np.asarray(high) - low
    q = np.divide(points - low, span, out=np.zeros_like(points, dtype=float), where=span > 0)
    x = np.rint(np.clip(q, 0, 1) * ((1 << 21) - 1)).astype(np.uint64)
    code = np.zeros(len(x), dtype=np.uint64)
    for bit in range(21):
        for axis in range(3):
            code |= ((x[:, axis] >> bit) & 1) << (3 * bit + axis)
    return code.astype(np.int64)


def box_levels(low, high, centers):
    """Morton-ordered leaves followed by each pairwise bounding level."""
    order = np.argsort(morton(centers, centers.min(axis=0), centers.max(axis=0)), kind="stable")
    levels = [(low[order], high[order])]
    while len(levels[-1][0]) > 1:
        lo, hi = levels[-1]
        first = np.arange(0, len(lo), 2)
        last = np.minimum(first + 1, len(lo) - 1)
        levels.append((np.minimum(lo[first], lo[last]), np.maximum(hi[first], hi[last])))
    return order, levels


def box_pairs(low, high, limit, *, padding, batch, context):
    """Stream unordered pairs of boxes not separated along a common axis.

    The middle dimension lists one static box or both endpoints of affine motion.
    Callers enforce their candidate limits in addition to the tree work bound.
    """
    if len(low) < 2:
        return
    order, levels = box_levels(low, high, (low + high).mean(axis=1) * 0.5)

    remaining = 64 * len(low) + 32 * limit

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
            raise ValueError(f"{context} box traversal budget exceeded")
        # The same strict order on an axis at BOTH ends separates every
        # vertex pair for the entire interval. Opposite orders allow a crossing.
        apart = np.any(
            np.all(hi[i] + padding < lo[j], axis=1) | np.all(hi[j] + padding < lo[i], axis=1),
            axis=1,
        )
        i, j = i[~apart], j[~apart]
        for k in range(0, len(i), batch):
            yield from descend(level - 1, i[k : k + batch], j[k : k + batch])

    if len(low) > 1:
        yield from descend(len(levels) - 1, np.array([0]), np.array([0]))
