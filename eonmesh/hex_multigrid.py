"""Symmetric aggregation V-cycles on the free-node Hex8 metric graph.

The graph is a scalar approximation to the stiffness of the vector-valued
variational problem. Coordinates see the same coarse spaces. The nonlinear
residual and line search are always evaluated on the original Q1 elements.
"""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu

from .hex_variational import EDGES, _load


def metric_graph(c, packed, free, *, diagonal=False):
    """Assemble Dirichlet graph with edge weights |W| ||row_i(W^-1)||^2 / 4."""
    n = int(free.sum())
    if not n:
        raise ValueError("Need free nodes to build a graph")
    index = np.full(len(free), -1, "i4")
    index[free] = np.arange(n, dtype="i4")
    ids = index[c]
    diag = np.zeros(n)
    if not diagonal:
        edges = []
    for i, pairs in enumerate(EDGES.reshape(3, 4, 2)):
        row = packed[:, 3 * i : 3 * i + 3]
        w = packed[:, 9] * np.einsum("ij,ij->i", row, row) * 0.25
        w = np.broadcast_to(w, (len(c),))
        for a, b in pairs:
            x, y = ids[:, a], ids[:, b]
            for side in (x, y):
                diag += np.bincount(side + 1, weights=w, minlength=n + 1)[1:]
            if not diagonal:
                ok = (x >= 0) & (y >= 0)
                edges.append((x[ok], y[ok], -w[ok]))
    if np.any(diag <= 0.0) or not np.isfinite(diag).all():
        raise ValueError("Free node outside the selected Hex8 domain")
    # A tiny diagonal shift also handles isolated components with free translations.
    diag *= 1.0 + 1.0e-8
    if diagonal:
        return diag
    a, b, val = (np.concatenate(arr) for arr in zip(*edges))
    g = coo_matrix((val, (a, b)), shape=(n, n)).tocsr()
    return (g + g.T + diags(diag)).tocsr()


class Hierarchy:
    """Galerkin aggregation, damped Jacobi smoothing and direct coarse solve."""

    def __init__(self, matrix, levels=4, *, coarse_size=48, smooth=2, parallel=False):
        if (
            type(levels) is not int
            or not 2 <= levels <= 16
            or type(smooth) is not int
            or not 1 <= smooth <= 12
            or type(coarse_size) is not int
            or not 1 <= coarse_size <= 4096
        ):
            raise ValueError("Invalid aggregation controls")
        self.pairs = []
        self.shapes = []
        self.cycles = 0
        self.coarse_correction_norm = 0.0
        A = matrix.astype(np.float64, copy=False).tocsr()
        self.smooth = smooth
        if not A.shape[0] or A.shape[0] != A.shape[1] or not np.isfinite(A.data).all():
            raise ValueError("Invalid multigrid operator")
        for k in range(levels):
            self.shapes.append(int(A.shape[0]))
            n = A.shape[0]
            diag = A.diagonal()
            if np.any(diag <= 0.0):
                raise ValueError("Expected a positive diagonal")
            if n <= coarse_size or k + 1 == levels:
                break
            A.sort_indices()
            if max(n, A.nnz) >= 2**31:
                raise ValueError("Use a smaller multigrid patch")
            agg = np.empty(n, "i4")
            size = _load(parallel).q1_aggregate(
                n,
                A.indptr.astype("i4", copy=False),
                A.indices.astype("i4", copy=False),
                A.data,
                agg,
            )
            if size == n:
                break
            P = csr_matrix((np.ones(n), agg, np.arange(n + 1, dtype="i4")), shape=(n, size))
            R = P.T.tocsr()
            self.pairs.append((A, P, R, (2.0 / 3.0) / diag[:, None]))
            A = (R @ (A @ P)).tocsr()
        self.last = A
        self.direct = splu(A.tocsc()) if n <= 4096 else None
        self.damping = (2.0 / 3.0) / diag[:, None]

    def _cycle(self, level, b):
        if level == len(self.pairs):
            if self.direct is not None:
                return self.direct.solve(b)
            x = np.zeros_like(b)
            for _ in range(12):
                x += self.damping * (b - self.last @ x)
            return x
        A, P, R, D = self.pairs[level]
        x = D * b
        for _ in range(1, self.smooth):
            x += D * (b - A @ x)
        correction = P @ self._cycle(level + 1, R @ (b - A @ x))
        if level == 0:
            self.coarse_correction_norm += float(np.sqrt(np.sum(correction**2)))
        x += correction
        for _ in range(self.smooth):
            x += D * (b - A @ x)
        return x

    def apply(self, rhs):
        b = np.asarray(rhs, float)
        if b.ndim not in (1, 2) or len(b) != self.shapes[0] or not np.isfinite(b).all():
            raise ValueError("Invalid multigrid residual")
        self.cycles += 1
        result = self._cycle(0, b.reshape(len(b), -1))
        return result.reshape(b.shape)
