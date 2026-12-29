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
