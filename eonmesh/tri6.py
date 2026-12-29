"""Bernstein representation for Tri6 in corner, 01, 12, 20 order."""

import numpy as np

EDGES = np.array([[0, 1], [1, 2], [2, 0]])
CHILD = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])
PARAMETERS = np.vstack([np.eye(3), np.eye(3)[EDGES].mean(axis=1)])


def bernstein(nodes):
    """Convert nodal values to quadratic Bernstein coefficients."""
    c = np.array(nodes, dtype=float, copy=True)
    c[:, 3:] = 2 * c[:, 3:] - 0.5 * (c[:, :3] + c[:, [1, 2, 0]])
    return c


def _restriction():
    """Quadratic blossom evaluated at each pair of child corners."""
    v = PARAMETERS[CHILD]
    s = np.vstack([np.column_stack([np.arange(3)] * 2), EDGES])
    a, b = v[:, s[:, 0]], v[:, s[:, 1]]
    i, j = EDGES.T
    return np.concatenate([a * b, a[:, :, i] * b[:, :, j] + a[:, :, j] * b[:, :, i]], axis=2)


_RESTRICT = _restriction().reshape(24, 6)


def children(c):
    return (_RESTRICT @ c).reshape(-1, 4, 6, c.shape[-1])
