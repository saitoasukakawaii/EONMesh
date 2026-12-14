"""Pyramid5 geometry quality for a bilinear base and collapsed apex."""
import numpy as np


def pyramid5_metrics(points, cells, *, relative_floor=1e-12):
    """Minimum reduced determinant and integrated volume for valid Pyramid5.

    Local node order: four cyclic base corners, then apex. For the map
    x=(1-t)B(r,s)+t A on [0,1]^3 the Jacobian determinant is
    (1-t)^2 D(r,s). D is bilinear; its minimum is at a base corner.
    The unavoidable coordinate singularity at the apex is factored out.
    This does not certify mixed-cell topology or general global overlap.
    """
    p, c = np.asarray(points), np.asarray(cells)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or c.ndim != 2 or c.shape[1] != 5
            or not len(c) or c.dtype.kind not in "iu" or c.min() < 0
            or c.max() >= len(p) or np.any(np.diff(np.sort(c, axis=1), axis=1) == 0)
            or type(relative_floor) not in (float, int) or not 0 < relative_floor < 1):
        raise ValueError("invalid Pyramid5 geometry or tolerance")
    p = p.astype(float, copy=False)
    minimum, volume = np.empty(len(c)), np.empty(len(c))
    for begin in range(0, len(c), 32768):
        x = p[c[begin:begin+32768]]
        x = x-x[:, :1]
        scale = np.max(np.abs(x), axis=(1, 2))
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("invalid Pyramid5 local scale")
        x /= scale[:, None, None]
        a, b, d, e, apex = x.transpose(1, 0, 2)
        u, v = b-a, e-a
        w = d-b-e+a
        z = []
        for r, s in ((0., 0.), (1., 0.), (1., 1.), (0., 1.)):
            base = a+r*u+s*v+r*s*w
            z.append(np.einsum("ij,ij->i", np.cross(u+s*w, v+r*w), apex-base))
        det = np.stack(z, axis=1)
        low = det.min(axis=1)
        if not np.isfinite(det).all() or np.any(low <= relative_floor):
            raise ValueError("nonpositive or unresolved reduced Pyramid5 Jacobian")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            physical_volume = scale**3*det.mean(axis=1)/3
        if np.any(physical_volume <= 0) or not np.isfinite(physical_volume).all():
            raise ValueError("Pyramid5 volume outside floating-point range")
        end = begin+len(x)
        minimum[begin:end], volume[begin:end] = low, physical_volume
    return dict(min_reduced_scaled_jacobian=minimum, volume=volume,
                reduced_jacobian_positive=True, apex_factor_removed=True)
