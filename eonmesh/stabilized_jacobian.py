"""Fixed-tau affine Tet4 stabilized pressure-row directional derivatives.

Independent inputs are current geometry, velocity, pressure, velocity rate
and mesh velocity. Derivatives are uncondensed pressure rows, not the full
FSI tangent. Tau and density are held fixed. No correction or solve.
"""
import numpy as np

from .stabilized_continuity import _array, _positive, pressure_rows


def pressure_action(current, cells, velocity, pressure, velocity_rate, mesh_velocity,
                    *, density, tau, convection=True, d_current=None,
                    d_velocity=None, d_pressure=None, d_velocity_rate=None,
                    d_mesh_velocity=None):
    """Apply the exact first derivative, including current volume and gradients.

    The five directions are independent; omit a direction to hold that field
    fixed. For BE/BDF2 endpoint increments with older histories held fixed,
    the caller may set d_velocity_rate = d_velocity/effective_dt and
    d_mesh_velocity = d_current/effective_dt. This does not differentiate tau.
    """
    # Reuse the public residual validation contract before differentiation.
    base = pressure_rows(current, cells, velocity, pressure, velocity_rate,
                         mesh_velocity, density=density, tau=tau, convection=convection)
    x, u, p, ud, w = map(lambda v: np.asarray(v, dtype=float),
                         (current, velocity, pressure, velocity_rate, mesh_velocity))
    t = np.asarray(cells)
    rho = _positive(density, "density")
    coef = _array(tau, "fixed tau")
    if coef.shape == ():
        coef = np.full(len(t), float(coef))

    def direction(value, field, name):
        if value is None:
            return np.zeros_like(field)
        value = _array(value, name)
        if value.shape != field.shape:
            raise ValueError("invalid " + name + " shape")
        return value

    dx, du, dp, dud, dw = (direction(v, f, name) for v, f, name in (
        (d_current, x, "current direction"), (d_velocity, u, "velocity direction"),
        (d_pressure, p, "pressure direction"), (d_velocity_rate, ud, "rate direction"),
        (d_mesh_velocity, w, "mesh velocity direction")))
    edges = x[t[:, 1:]] - x[t[:, :1]]
    grad = np.linalg.inv(edges).transpose(0, 2, 1)
    grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
    volume = base["cell_volume"]
    # H_ij = d(dx_i)/d(x_j). For each P1 cell, dV=V*tr(H),
    # and d(grad N_a)=-H^T*grad N_a.
    H = np.einsum("eai,eaj->eij", dx[t], grad)
    dvolume = volume * np.trace(H, axis1=1, axis2=2)
    dgrad = -np.einsum("eai,eij->eaj", grad, H)
    gu = np.einsum("eai,eaj->eij", u[t], grad)
    dgu = (np.einsum("eai,eaj->eij", du[t], grad)
           + np.einsum("eai,eaj->eij", u[t], dgrad))
    gp = np.einsum("ea,eaj->ej", p[t], grad)
    dgp = (np.einsum("ea,eaj->ej", dp[t], grad)
           + np.einsum("ea,eaj->ej", p[t], dgrad))
    div = np.trace(gu, axis1=1, axis2=2)
    ddiv = np.trace(dgu, axis1=1, axis2=2)
    strong = rho * ud[t].mean(axis=1) + gp
    dstrong = rho * dud[t].mean(axis=1) + dgp
    if convection:
        c = (u[t] - w[t]).mean(axis=1)
        dc = (du[t] - dw[t]).mean(axis=1)
        strong += rho * np.einsum("eij,ej->ei", gu, c)
        dstrong += rho * (np.einsum("eij,ej->ei", dgu, c)
                          + np.einsum("eij,ej->ei", gu, dc))
    value = div[:, None]/4 + coef[:, None]*np.einsum("eaj,ej->ea", grad, strong)
    tangent = ddiv[:, None]/4 + coef[:, None]*(
        np.einsum("eaj,ej->ea", dgrad, strong) + np.einsum("eaj,ej->ea", grad, dstrong))
    out = np.zeros(len(x))
    np.add.at(out, t.ravel(), (dvolume[:, None]*value + volume[:, None]*tangent).ravel())
    if not np.isfinite(out).all():
        raise ValueError("nonfinite stabilized pressure-row action")
    return out


def frozen_geometry_blocks(current, cells, velocity, pressure, velocity_rate, mesh_velocity,
                           *, density, tau, convection=True):
    """Sparse (n,3n)/(n,n) partial derivatives at fixed geometry and tau.

    Vector columns use node-major order. The blocks act on independent
    velocity, pressure, velocity-rate and mesh-velocity directions.
    """
    from scipy.sparse import coo_matrix

    base = pressure_rows(current, cells, velocity, pressure, velocity_rate,
                         mesh_velocity, density=density, tau=tau, convection=convection)
    x, u, w = map(lambda v: np.asarray(v, dtype=float), (current, velocity, mesh_velocity))
    t = np.asarray(cells)
    rho = _positive(density, "density")
    coef = _array(tau, "fixed tau")
    if coef.shape == ():
        coef = np.full(len(t), float(coef))
    edges = x[t[:, 1:]] - x[t[:, :1]]
    g = np.linalg.inv(edges).transpose(0, 2, 1)
    g = np.concatenate((-g.sum(axis=1, keepdims=True), g), axis=1)
    V = base["cell_volume"]
    factor = V*coef*rho
    shape = (len(t), 4, 4, 3)
    velocity_block = np.broadcast_to(V[:, None, None, None]*g[:, None, :, :]/4, shape).copy()
    rate_block = np.broadcast_to(factor[:, None, None, None]*g[:, :, None, :]/4, shape)
    mesh_block = np.zeros(shape)
    if convection:
        gu = np.einsum("eai,eaj->eij", u[t], g)
        c = (u[t] - w[t]).mean(axis=1)
        stream = np.einsum("ebj,ej->eb", g, c)
        direct = np.einsum("eai,eik->eak", g, gu)/4
        velocity_block += factor[:, None, None, None]*(g[:, :, None, :]*stream[:, None, :, None]
                                                           + direct[:, :, None, :])
        mesh_block -= factor[:, None, None, None]*direct[:, :, None, :]
    pressure_block = (V*coef)[:, None, None]*np.einsum("eaj,ebj->eab", g, g)
    row = np.broadcast_to(t[:, :, None, None], shape).ravel()
    col = np.broadcast_to((3*t[:, :, None] + np.arange(3))[:, None, :, :], shape).ravel()

    def vector_block(block):
        return coo_matrix((block.ravel(), (row, col)), shape=(len(x), 3*len(x))).tocsr()

    prows = np.broadcast_to(t[:, :, None], pressure_block.shape).ravel()
    pcols = np.broadcast_to(t[:, None, :], pressure_block.shape).ravel()
    Bp = coo_matrix((pressure_block.ravel(), (prows, pcols)), shape=(len(x), len(x))).tocsr()
    blocks = dict(velocity=vector_block(velocity_block), pressure=Bp,
                  velocity_rate=vector_block(rate_block), mesh_velocity=vector_block(mesh_block))
    if any(not np.isfinite(B.data).all() for B in blocks.values()):
        raise ValueError("nonfinite stabilized pressure-row block")
    return blocks
