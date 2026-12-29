"""Positive-weight simplex quadrature for straight and curved tetrahedra."""

from functools import lru_cache

import numpy as np

from .tet10_quality import EDGE_ORDER
from .tri6 import EDGES

_BATCH = 20000


@lru_cache(maxsize=64)
def rule(dim, order, quadratic):
    """Collapsed Gauss-Jacobi product, exact for total degree 2*order-1."""
    from scipy.special import roots_jacobi

    if dim not in (2, 3) or type(order) is not int or not 1 <= order <= 20:
        raise ValueError("invalid simplex quadrature")
    grid = np.indices((order,) * dim).reshape(dim, -1)
    remaining = np.ones(order**dim)
    w = np.ones_like(remaining)
    bary = np.empty((len(w), dim + 1))
    for d, ids in enumerate(grid):
        power = dim - d - 1
        x, weight = roots_jacobi(order, power, 0)
        u = (1 + x[ids]) * 0.5
        bary[:, d + 1] = remaining * u
        remaining *= 1 - u
        w *= weight[ids] / 2 ** (power + 1)
    bary[:, 0] = remaining
    g = np.vstack([-np.ones(dim), np.eye(dim)])
    if not quadratic:
        return w, bary, np.broadcast_to(g, (len(w), *g.shape))
    i, j = np.asarray(EDGE_ORDER if dim == 3 else EDGES).T
    n = np.column_stack([bary * (2 * bary - 1), 4 * bary[:, i] * bary[:, j]])
    grad = np.concatenate(
        [(4 * bary - 1)[:, :, None] * g, 4 * (bary[:, i, None] * g[j] + bary[:, j, None] * g[i])],
        axis=1,
    )
    return w, n, grad


def _jacobian(x, dn):
    # Rows are derivatives of physical coordinates w.r.t. each reference axis.
    j = dn.transpose(0, 2, 1) @ (x - x[:, :1])[:, None]
    a, b, c = j.transpose(2, 0, 1, 3)
    cof = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=2)
    det = np.einsum("bqi,bqi->bq", a, cof[:, :, 0])
    if not np.isfinite(det).all() or np.any(det <= 0):
        raise ValueError("invalid tetrahedral Jacobian in quadrature")
    return cof, det


def matrices(x, k, *, mass=True):
    """Consistent mass and physical unit-diffusion stiffness for one batch."""
    w, n, g = rule(3, k, x.shape[1] == 10)
    cofactor, det = _jacobian(x, g)
    gradients = (g @ cofactor) * np.sqrt(w / det)[:, :, None, None]
    B = gradients.transpose(0, 2, 1, 3).reshape(len(x), x.shape[1], -1)
    K = B @ B.transpose(0, 2, 1)
    weights = w * det
    M = n.T @ (weights[:, :, None] * n) if mass else None
    return M, K, weights.sum(axis=1)


def integrate(points, cells, cfg):
    """Keep degree-seven mass exact. Increase stiffness order locally."""
    m, n = cells.shape
    M = np.empty((m, n, n))
    K = np.empty_like(M)
    volume = np.empty(m)
    change = np.zeros(m)
    order = np.full(m, 2, dtype=np.int64)
    if n == 4:
        for start in range(0, m, _BATCH // 8):
            part = slice(start, start + _BATCH // 8)
            M[part], K[part], volume[part] = matrices(points[cells[part]], 2)
    else:
        active = np.arange(m)
        for k in range(3, cfg["max_order"] + 1):
            batch = max(1, _BATCH // (k**3))
            for start in range(0, len(active), batch):
                ids = active[start : start + batch]
                mass, stiffness, v = matrices(points[cells[ids]], k, mass=k == 4)
                if k == 4:
                    M[ids], volume[ids] = mass, v
                if k > 3:
                    scale = np.linalg.norm(stiffness, axis=(1, 2))
                    change[ids] = np.linalg.norm(stiffness - K[ids], axis=(1, 2)) / scale
                K[ids] = stiffness
                order[ids] = k
            if k >= 4:
                active = active[change[active] > cfg["tolerance"]]
            if not len(active):
                break
    if (
        not all(np.isfinite(arr).all() for arr in (M, K, change, volume))
        or np.any(volume <= 0)
        or np.max(np.abs(M.sum(axis=(1, 2)) / volume - 1)) > 1e-11
    ):
        raise ValueError("inconsistent Tet4/Tet10 integral")
    # Negative corner basis integrals are expected even on regular P2 tetrahedra.
    # Test the consistent mass and stiffness with the constant mode fixed.
    try:
        np.linalg.cholesky(M)
        np.linalg.cholesky(K[:, 1:, 1:])
    except np.linalg.LinAlgError as exc:
        raise ValueError("indefinite local mass or reduced stiffness") from exc
    if cfg["require_convergence"] and change.max() > cfg["tolerance"]:
        raise ValueError(
            f"Tet10 stiffness quadrature unresolved at block cell {change.argmax()}, "
            f"order {cfg['max_order']}, relative change {change.max():.6g}"
        )
    return M, K, dict(Volume_m3=volume, QuadratureOrder=order, RelativeStiffnessChange=change)


def surface(nodes, faces):
    """Independent integral of basis times outward area vector on Tri3/Tri6."""
    w, n, g = rule(2, 3, faces.shape[1] == 6)
    load = np.empty((*faces.shape, 3), dtype=float)
    for start in range(0, len(faces), 2048):
        part = slice(start, start + 2048)
        x = nodes[faces[part]]
        t = g.transpose(0, 2, 1) @ (x - x[:, :1])[:, None]
        area = np.cross(t[:, :, 0], t[:, :, 1])
        load[part] = (n.T * w) @ area
    return load


def error_integrals(points, cells, quadrature, solution, center, length):
    """Integrate the squared error of u=|x-center|²/(2*length²).

    The pulled-back squared value error times the determinant has degree
    at most eleven. The H1 seminorm uses the converged stiffness order or
    at least six points per collapsed coordinate on quadratic cells.
    """
    values = np.empty(len(cells))
    slopes = np.empty(len(cells))
    quadratic = cells.shape[1] == 10
    orders = np.maximum(quadrature, 6 if quadratic else 3)
    for k in np.unique(orders):
        k = int(k)
        w, n, g = rule(3, k, quadratic)
        ids = np.flatnonzero(orders == k)
        batch = max(1, _BATCH // k**3)
        for start in range(0, len(ids), batch):
            j = ids[start : start + batch]
            conn = cells[j]
            x = (points[conn] - center) / length
            cof, det = _jacobian(x, g)
            dx = n @ x
            u = solution[conn]
            error = u @ n.T - 0.5 * np.sum(dx**2, axis=2)
            grad = np.einsum("bn,qni->bqi", u - u[:, :1], g)
            grad = np.einsum("bqi,bqij->bqj", grad, cof) / det[:, :, None]
            weights = det * w * length**3
            values[j] = np.sum(weights * error**2, axis=1)
            slopes[j] = np.sum(weights * np.sum((grad - dx) ** 2, axis=2), axis=1)
    if not np.isfinite(values + slopes).all():
        raise ValueError("invalid manufactured error integrals")
    return values, slopes
