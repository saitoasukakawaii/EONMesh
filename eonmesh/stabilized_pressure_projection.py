"""Pressure-only correction of connected affine Tet4 fixed-tau ALE rows.

The mesh, velocity, velocity rate and mesh velocity are held fixed. This
solves the uncondensed pressure-test equations, not the momentum equations
or a complete FSI restart. No pressure boundary values are imposed; the
current volume-weighted mean of the input pressure fixes its constant gauge.
"""
import math
import numpy as np

from .stabilized_continuity import _array, _positive, pressure_rows


class PressureCompatibilityError(ValueError):
    """Fixed velocity flux is incompatible with the constant pressure test."""

    def __init__(self, net_flux, limit):
        self.net_flux = net_flux
        self.limit = limit
        super().__init__(f"incompatible fixed velocity net flux: {net_flux:.17g}, limit={limit:.17g}")


def project_pressure(current, cells, velocity, pressure, velocity_rate, mesh_velocity,
                     *, density, tau, convection=True, rtol=1e-10, atol=1e-12):
    """Return corrected pressure and diagnostics; require all tau > 0.

    The pressure-block nullspace must be one global constant (connected
    fluid mesh). The absolute tolerance is in pressure-row residual units.
    Flux compatibility and the full original residual are checked without
    altering the RHS or discarding the anchored row from acceptance.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    rel = _positive(rtol, "pressure projection rtol")
    absolute = _positive(atol, "pressure projection atol", zero=True)
    if rel > 1e-8:
        raise ValueError("pressure projection rtol exceeds 1e-8")
    args = (current, cells, velocity, pressure, velocity_rate, mesh_velocity)
    controls = dict(density=density, tau=tau, convection=convection)
    base = pressure_rows(*args, **controls)
    x = _array(current, "current coordinates")
    p = _array(pressure, "pressure")
    t = np.asarray(cells)
    coef = _array(tau, "fixed tau")
    if coef.shape == ():
        coef = np.full(len(t), float(coef))
    if np.any(coef <= 0):
        raise ValueError("pressure-only projection requires strictly positive tau")
    n = len(x)
    row = np.broadcast_to(t[:, :, None], (len(t), 4, 4)).ravel()
    col = np.broadcast_to(t[:, None, :], (len(t), 4, 4)).ravel()
    graph = coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("pressure-only projection requires one connected fluid component")
    V = base["cell_volume"]
    net = math.fsum(base["galerkin"])
    flux_scale = math.fsum(np.abs(base["galerkin"]))
    flux_limit = absolute + rel*flux_scale
    if not np.isfinite(flux_limit):
        raise ValueError("nonfinite flux compatibility scale")
    if abs(net) > flux_limit:
        raise PressureCompatibilityError(net, flux_limit)
    lump = np.bincount(t.ravel(), weights=np.repeat(V/4, 4), minlength=n)
    total = math.fsum(lump)
    if not np.isfinite(total) or total <= 0 or np.any(lump <= 0):
        raise ValueError("invalid pressure gauge weights")
    weight = lump/total
    anchor = int(np.argmax(lump))
    free = np.delete(np.arange(n), anchor)
    edges = x[t[:, 1:]]-x[t[:, :1]]
    grad = np.linalg.inv(edges).transpose(0, 2, 1)
    grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
    local = (V*coef)[:, None, None]*np.einsum("eaj,ebj->eab", grad, grad)
    A = coo_matrix((local.ravel(), (row, col)), shape=(n, n)).tocsr()
    A.eliminate_zeros()
    if not np.isfinite(A.data).all() or np.any(A.diagonal() <= 0):
        raise ValueError("invalid stabilized pressure block")
    delta = np.zeros(n)
    try:
        delta[free] = splu(A[free][:, free].tocsc()).solve(-base["residual"][free])
    except RuntimeError as exc:
        raise ValueError("pressure block factorization failed") from exc
    delta -= float(weight@delta)
    result = p+delta
    if not np.isfinite(result).all():
        raise ValueError("nonfinite pressure correction")
    gauge_error = abs(float(weight@(result-p)))
    gauge_limit = float(128*np.finfo(float).eps*max(float(np.max(np.abs(p))),
                                                   float(np.max(np.abs(result)))))
    if gauge_error > gauge_limit:
        raise ValueError("pressure mean gauge audit failed")
    after = pressure_rows(current, cells, velocity, result, velocity_rate,
                          mesh_velocity, **controls)
    # Scale by the final split terms rather than the arbitrary magnitude of
    # the input pressure guess, and check the anchored row as well.
    scale = max(float(np.max(np.abs(after[k]))) for k in
                ("galerkin", "pspg_inertia", "pspg_advection", "pspg_pressure"))
    limit = absolute+rel*scale
    err = float(np.max(np.abs(after["residual"])))
    if not np.isfinite(limit) or err > limit:
        raise ValueError(f"full stabilized pressure residual failed: {err:.17g}, limit={limit:.17g}")
    return result, dict(nodes=n, cells=len(t), pressure_block_nnz=A.nnz,
                        anchor=anchor, net_flux=net, flux_limit=flux_limit,
                        residual_before=float(np.max(np.abs(base["residual"]))),
                        residual_after=err, residual_limit=limit,
                        pressure_mean_before=float(weight@p),
                        pressure_mean_after=float(weight@result),
                        gauge_error=gauge_error, gauge_limit=gauge_limit,
                        max_pressure_correction=float(np.max(np.abs(result-p))),
                        rtol=rel, atol=absolute)
