"""First-order isoparametric bases for compatible linear mixed elements.

Pyramid5 uses collapsed coordinates (r, s, t) on the cube. The first
two physical-coordinate derivatives carry the factor (1-t). Neither
the quadrature nor the trace tests differentiate at the apex.
"""

from functools import lru_cache

import numpy as np

from .mixed_transition import _PYRAMID
from .profile_sweep import _HEX
from .pyramid_quality import pyramid5_metrics
from .quality import _OUTWARD, _metrics
from .wedge_quality import _QUAD, _TRI, _wedge_metrics

FACES = {
    "tetra": _OUTWARD.tolist(),
    "wedge": _TRI.tolist() + _QUAD.tolist(),
    "pyramid": _PYRAMID,
    "hexahedron": _HEX,
}
_SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
_CUBE = np.column_stack((np.tile(_SQUARE, (2, 1)), np.repeat([0.0, 1.0], 4)))
_SIMPLEX = np.vstack((np.zeros(3), np.eye(3)))
REFERENCE = {
    "tetra": _SIMPLEX,
    "wedge": _CUBE[[0, 1, 3, 4, 5, 7]],
    "pyramid": _CUBE[:5],
    "hexahedron": _CUBE,
}


def plane(n, rs):
    r, s = rs.T
    if n == 3:
        val = np.column_stack((1.0 - r - s, r, s))
        deriv = np.broadcast_to([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], (len(rs), 3, 2))
    else:
        x = np.where(_SQUARE[None, :, 0], r[:, None], 1.0 - r[:, None])
        y = np.where(_SQUARE[None, :, 1], s[:, None], 1.0 - s[:, None])
        val = x * y
        deriv = np.stack((y * (2 * _SQUARE[:, 0] - 1), x * (2 * _SQUARE[:, 1] - 1)), axis=2)
    return val, deriv


def basis(name, xyz):
    if name == "tetra":
        return np.column_stack((1.0 - xyz.sum(axis=1), xyz)), np.broadcast_to(
            np.vstack((-np.ones(3), np.eye(3))), (len(xyz), 4, 3)
        )
    n = 3 if name == "wedge" else 4
    base, dr = plane(n, xyz[:, :2])
    t = xyz[:, 2, None]
    val = np.empty((len(xyz), len(REFERENCE[name])))
    grad = np.zeros((*val.shape, 3))
    val[:, :n] = (1.0 - t) * base
    grad[:, :n, :2] = (1.0 - t[:, :, None]) * dr
    grad[:, :n, 2] = -base
    if name == "pyramid":
        val[:, 4:] = t
        grad[:, 4, 2] = 1.0
    else:
        val[:, n:] = t * base
        grad[:, n:, :2] = t[:, :, None] * dr
        grad[:, n:, 2] = base
    return val, grad


@lru_cache(maxsize=32)
def quadrature(name, order):
    if name == "tetra":
        # Four symmetric barycentric points integrate quadratic mass entries exactly.
        b = (5.0 - np.sqrt(5.0)) / 20.0
        q = np.full((4, 4), b) + np.eye(4) * (1.0 - 4 * b)
        xyz = q[:, 1:]
        w = np.full(4, 1.0 / 24.0)
    else:
        a, b = np.polynomial.legendre.leggauss(order)
        i, j, k = np.indices((order,) * 3).reshape(3, -1)
        xyz = (np.column_stack((a[i], a[j], a[k])) + 1.0) / 2
        w = b[i] * b[j] * b[k] / 8
        if name == "wedge":
            xyz[:, 1] *= 1.0 - xyz[:, 0]
            w *= 1.0 - xyz[:, 0]
    values, grad = basis(name, xyz)
    return values, grad, w


def trace_error(name):
    """Compare every local trace with standard Tri3 or Quad4 interpolation."""
    corners = REFERENCE[name]
    residual = 0.0
    for face in FACES[name]:
        n = len(face)
        pts = np.array([[0.03, 0.55], [0.2, 0.13], [0.57, 0.31], [0.1, 0.06], [0.33, 0.35]])
        if n == 4:
            pts = np.vstack((pts, 1.0 - pts))
        coeff, _ = plane(n, pts)
        target = np.zeros((len(pts), len(corners)))
        target[:, face] = coeff
        q = target @ corners
        if name == "pyramid":
            q[:, :2] /= 1.0 - q[:, 2, None]
        actual, _ = basis(name, q)
        residual = max(residual, float(np.max(abs(actual - target))))
    return residual


def _subdivide(control, limit):
    """Certify triquadratic det(J) on [0,1]^3 by tensor de Casteljau splits."""
    work = [(control, 0)]
    bound = np.inf
    visited = 0
    while work:
        b, depth = work.pop()
        visited += 1
        low = b.min()
        if low > limit:
            bound = min(bound, low)
            continue
        if b[::2, ::2, ::2].min() <= limit:
            raise ValueError("nonpositive or unresolved Hex8 Jacobian")
        if depth >= 7 or visited >= 8192:
            raise ValueError("Hex8 Bernstein Jacobian bound remains unresolved")
        # Split the three tensor axes at 1/2 without sampling at new points.
        children = [b]
        for axis in range(3):
            out = []
            for item in children:
                a, c, d = np.moveaxis(item, axis, 0)
                mid = (a + 2 * c + d) * 0.25
                out.append(np.stack((a, (a + c) * 0.5, mid), axis=axis))
                out.append(np.stack((mid, (c + d) * 0.5, d), axis=axis))
            children = out
        work.extend((child, depth + 1) for child in children)
    return bound


def _boxes(x):
    q = np.indices((3, 3, 3)).reshape(3, -1).T * 0.5
    _, grad = basis("hexahedron", q)
    d = np.linalg.det(grad.transpose(0, 2, 1)[None] @ x[:, None]).reshape(-1, 3, 3, 3)
    if not np.isfinite(d).all():
        raise ValueError("nonfinite Hex8 determinant")
    # Values at 0,1/2,1 to degree-two Bernstein coefficients in each axis.
    coeff = d.copy()
    for i in range(1, 4):
        v = np.moveaxis(coeff, i, 0)
        v[1] = 2 * v[1] - 0.5 * (v[0] + v[2])
    limit = 1.0e-12 * np.ptp(x, axis=1).max(axis=1) ** 3
    if (d.min(axis=(1, 2, 3)) <= limit).any():
        raise ValueError("nonpositive or unresolved Hex8 Jacobian")
    minimum = coeff.min(axis=(1, 2, 3))
    for i in np.flatnonzero(minimum <= limit):
        minimum[i] = _subdivide(coeff[i], limit[i])
    return minimum, coeff.mean(axis=(1, 2, 3))


def geometry(name, p, c):
    """Return a determinant lower bound (reduced for pyramids) and exact volume."""
    if name == "tetra":
        v = _metrics(p, c)[0]
        return 6.0 * v, v
    if name == "wedge":
        return _wedge_metrics(p, c)
    if name == "pyramid":
        data = pyramid5_metrics(p, c)
        h = abs(p[c] - p[c[:, :1]]).max(axis=(1, 2))
        return data["min_reduced_scaled_jacobian"] * h**3, data["volume"]
    if name == "hexahedron":
        return _boxes(p[c] - p[c[:, :1]])
    raise ValueError("unsupported volume element")


@lru_cache(maxsize=20)
def _pyramid_base_rule(order):
    a, b = np.polynomial.legendre.leggauss(order)
    i, j = np.indices((order, order)).reshape(2, -1)
    xyz = np.column_stack(((a[i] + 1) / 2, (a[j] + 1) / 2, np.zeros(len(i))))
    n, grad = basis("pyramid", xyz)
    return n, grad, b[i] * b[j] / 4


def integrate_pyramid(x, order):
    """Integrate the collapsed height analytically, with Gauss points on the base.

    At fixed (r,s) the two tangential derivatives of both X and N carry
    the same factor (1-t), so the physical gradient is independent of t.
    The reduced determinant is the one at t=0. The integrals of its
    (1-t)^2 factor against 1, (1-t)^2, t(1-t), t^2 are 1/3, 1/5, 1/20, 1/30.
    """
    n, grad, w = _pyramid_base_rule(order)
    dx, measure = _physical(x, grad, w)
    mass = np.empty((len(x), 5, 5))
    base = n[:, :4]
    mass[:, :4, :4] = (base.T @ (base[None] * measure[:, :, None])) / 5
    mass[:, :4, 4] = (measure @ base) / 20
    mass[:, 4, :4] = mass[:, :4, 4]
    mass[:, 4, 4] = measure.sum(axis=1) / 30
    stiffness = np.einsum("bqik,bqjk->bij", dx, dx * measure[:, :, None, None], optimize=True) / 3
    return mass, stiffness


def _physical(x, grad, w):
    # J is [reference derivative, physical coordinate]; grad_x N = grad_q N J^-T.
    j = grad.transpose(0, 2, 1)[None] @ x[:, None]
    det = np.linalg.det(j)
    if not np.isfinite(det).all() or (det <= 0).any():
        raise ValueError("nonpositive quadrature determinant")
    dx = grad[None] @ np.linalg.inv(j).transpose(0, 1, 3, 2)
    return dx, det * w


def integrate(name, x, order):
    n, grad, w = quadrature(name, order)
    dx, measure = _physical(x, grad, w)
    mass = n.T @ (n[None] * measure[:, :, None])
    stiffness = np.einsum("bqik,bqjk->bij", dx, dx * measure[:, :, None, None], optimize=True)
    return mass, stiffness
