"""Clip convex triangular footprints in a common barycentric frame."""

import numpy as np


def clip_barycentric(fs):
    """Return vertices in simultaneous barycentric coordinates of both faces."""
    poly = np.hstack((np.eye(3), fs))
    for axis in range(3, 6):
        keep = poly[:, axis] >= 0
        if keep.all():
            continue
        if not keep.any():
            return None
        q = []
        for i, b in enumerate(poly):
            a = poly[i - 1]
            if keep[i - 1] != keep[i]:
                t = a[axis] / (a[axis] - b[axis])
                cut = a + t * (b - a)
                cut[axis] = 0.0
                q.append(cut)
            if keep[i]:
                q.append(b)
        if len(q) < 3:
            return None
        poly = np.asarray(q)
    return poly
