"""Conservative whole-reference-cell determinant check for quadratic Tet10."""
from math import factorial

import numpy as np


# This explicit local ordering is not an implicit file-format conversion.
EDGE_ORDER = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_MULTI = np.asarray([(a, b, c, 3-a-b-c)
                     for a in range(4) for b in range(4-a)
                     for c in range(4-a-b)], dtype=int)
_LATTICE = _MULTI/3.
_GRAD_L = np.asarray([[-1., -1., -1.], [1., 0., 0.],
                      [0., 1., 0.], [0., 0., 1.]])
_COEFF = np.asarray([factorial(3)/np.prod([factorial(int(x)) for x in m])
                     for m in _MULTI])
_BASIS = np.prod(_LATTICE[:, None, :]**_MULTI[None, :, :], axis=2)*_COEFF
# Each determinant is a cubic polynomial. Solve the 20-node Bernstein
# interpolation problem once, then audit actual coefficient bounds.
_TO_BERNSTEIN = np.linalg.inv(_BASIS)


def _grad(l):
    corner = (4*l[:, :, None]-1)*_GRAD_L[None]
    edge = np.stack([4*(l[:, i, None]*_GRAD_L[j]+l[:, j, None]*_GRAD_L[i])
                     for i, j in EDGE_ORDER], axis=1)
    return np.concatenate((corner, edge), axis=1)


def jacobian_audit(points, cells, *, relative_floor=1e-10, backend="python"):
    """Classify positive, nonpositive-sampled, or unresolved Tet10 geometry.

    The determinant is cubic in barycentric coordinates. Strictly positive
    Bernstein coefficients imply positivity everywhere in exact arithmetic.
    A conservative scaled numerical floor is applied; no interval-arithmetic
    proof is claimed. A nonpositive coefficient alone is not an inversion.
    Local nodes are four corners followed by EDGE_ORDER. Positive corner
    orientation is required, and no geometry or solver state is modified.
    """
    p, t = np.asarray(points), np.asarray(cells)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or t.ndim != 2 or t.shape[1] != 10
            or not len(t) or t.dtype.kind not in "iu" or t.min() < 0
            or t.max() >= len(p) or np.any(np.diff(np.sort(t, axis=1), axis=1) == 0)
            or type(relative_floor) not in (int, float) or not 0 < relative_floor < 1):
        raise ValueError("invalid Tet10 geometry or tolerance")
    p = p.astype(float, copy=False)
    if backend == "native":
        from .native import core
        low, high, sampled, status = core().tet10(p, t, relative_floor)
    elif backend == "python":
        low, high, sampled, status = _bounds(p, t, relative_floor)
    else:
        raise ValueError("unknown Tet10 backend")
    return dict(status=status, min_bernstein_scaled=low, max_bernstein_scaled=high,
                min_sampled_scaled=sampled, relative_floor=float(relative_floor),
                all_positive=bool(np.all(status == 1)),
                sampled_nonpositive=int(np.count_nonzero(status == -1)),
                unresolved=int(np.count_nonzero(status == 0)),
                exact_arithmetic_certificate=False)



def _bounds(p, t, relative_floor):
    low, high, sampled = (np.empty(len(t)) for _ in range(3))
    status = np.empty(len(t), dtype=np.int8)
    g = _grad(_LATTICE)
    for begin in range(0, len(t), 4096):
        x = p[t[begin:begin+4096]]
        x = x-x[:, :1]
        scale = np.max(np.abs(x), axis=(1, 2))
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("invalid Tet10 local scale")
        x /= scale[:, None, None]
        corner_det = np.linalg.det(x[:, 1:4])
        if not np.isfinite(corner_det).all() or np.any(corner_det <= 0):
            raise ValueError("nonpositive Tet10 corner orientation")
        jac = np.einsum("eni,snj->esij", x, g)
        det = np.linalg.det(jac)
        b = det@_TO_BERNSTEIN.T
        if not np.isfinite(b).all() or not np.isfinite(det).all():
            raise ValueError("nonfinite Tet10 determinant")
        end = begin+len(x)
        s = det.min(axis=1)
        lo, hi = b.min(axis=1), b.max(axis=1)
        low[begin:end], high[begin:end], sampled[begin:end] = lo, hi, s
        # -1 is direct nonpositive sample evidence; 0 is unresolved
        # rather than accepted; +1 is the sufficient Bernstein gate.
        status[begin:end] = np.where(s <= 0, -1,
                                     np.where(lo > relative_floor, 1, 0))
    return low, high, sampled, status
