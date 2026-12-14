"""Independent complex-step quadrature audit for archived solid endpoints.

No production residual, gradient helper, or BDF helper in the oracle.
The audit compares each physical contribution before comparing total rows.
"""
import numpy as np


def complex_step_rows(X, t, d, v, pd, pv, dt, *, od, ov, previous_dt,
                      dd, dv, young, poisson, density, step=1e-24):
    # The real base has positive det(F); log is analytic near that base.
    dc = d + 1j*step*dd
    vc = v + 1j*step*dv
    alpha = 1/dt
    if previous_dt:
        alpha += 1/(dt+previous_dt)
        gamma = dt/(previous_dt*(dt+previous_dt))
        dr = alpha*(dc-pd)-gamma*(pd-od)
        acc = alpha*(vc-pv)-gamma*(pv-ov)
    else:
        dr = alpha*(dc-pd)
        acc = alpha*(vc-pv)
    mu = young/(2*(1+poisson))
    lam = young*poisson/((1+poisson)*(1-2*poisson))
    low = (5-np.sqrt(5))/20
    shape = np.full((4, 4), low)
    np.fill_diagonal(shape, 1-3*low)
    internal = np.zeros(X.shape, dtype=complex)
    inertia = np.zeros_like(internal)
    for cell in t:
        edge = (X[cell[1:]]-X[cell[0]]).T
        volume = np.linalg.det(edge)/6
        g = np.linalg.solve(edge, np.eye(3))
        g = np.vstack((-g.sum(0), g))
        F = np.eye(3)+dc[cell].T@g
        P = mu*F+(lam*np.log(np.linalg.det(F))-mu)*np.linalg.inv(F).T
        internal[cell] += volume*(g@P.T)
        for N in shape:
            inertia[cell] += (density*volume/4)*N[:, None]*(N@acc[cell])[None, :]
    vals = dict(internal=internal, inertia=inertia, residual=internal+inertia,
                displacement_rate=dr, acceleration=acc, kinematic_residual=dr-vc)
    return {name: val.imag/step for name, val in vals.items()}


def _relative_error(actual, expected, scale):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('nonfinite solid tangent audit')
    return float(np.max(np.abs(actual-expected))/scale)


def audit_endpoint(X, t, d, v, pd, pv, dt, *, od, ov, previous_dt, caps,
                   young, poisson, density):
    """Compare JVP, assembled CSR, and independent quadrature at one checkpoint."""
    from eonmesh.solid_dynamics_tangent import history_action, solid_blocks

    cfg = dict(young=young, poisson=poisson, density=density)
    blocks = solid_blocks(X, t, d, **cfg)
    K, M = blocks['displacement'], blocks['acceleration']
    rng = np.random.default_rng(58201)
    length = float(np.max(np.ptp(X, axis=0)))
    a, b = rng.standard_normal(X.shape), rng.standard_normal(X.shape)
    a *= length/np.max(np.abs(a))
    b *= (length/dt)/np.max(np.abs(b))
    a[caps] = 0.
    b[caps] = 0.
    zero = np.zeros_like(a)
    alpha = 1/dt + (1/(dt+previous_dt) if previous_dt else 0.)
    reports = {}
    limit = 5e-9
    for name, dd, dv in (('displacement', a, zero), ('velocity', zero, b), ('mixed', a, b)):
        kwargs = dict(od=od, ov=ov, previous_dt=previous_dt, dd=dd, dv=dv, **cfg)
        oracle = complex_step_rows(X, t, d, v, pd, pv, dt, **kwargs)
        oracle2 = complex_step_rows(X, t, d, v, pd, pv, dt, step=1e-20, **kwargs)
        action = history_action(X, t, d, v, pd, pv, dt,
                                older_displacement=od, older_velocity=ov,
                                previous_dt=previous_dt, d_displacement=dd,
                                d_velocity=dv, **cfg)
        i = (K@dd.ravel()).reshape(d.shape)
        m = (M@(alpha*dv).ravel()).reshape(d.shape)
        assembled = dict(internal=i, inertia=m, residual=i+m,
                         displacement_rate=alpha*dd, acceleration=alpha*dv,
                         kinematic_residual=alpha*dd-dv)
        errors = {}
        for key in oracle:
            # Mixed rows can cancel; scale totals by their constituent rows.
            terms = {'residual': ('internal', 'inertia'),
                     'kinematic_residual': ('displacement_rate',)}.get(key, (key,))
            scale = max(float(np.max(np.abs(oracle[k]))) for k in terms)
            if key == 'kinematic_residual':
                scale = max(scale, float(np.max(np.abs(dv))))
            if scale == 0.:
                # A structurally zero direction must be exactly zero.
                for arr in (oracle[key], oracle2[key], action[key], assembled[key]):
                    if np.any(arr != 0.):
                        raise ValueError('nonzero action for a zero '+key+' direction')
                errors[key] = dict(jvp=0., csr=0., oracle_step=0.)
                continue
            errors[key] = dict(jvp=_relative_error(action[key], oracle[key], scale),
                               csr=_relative_error(assembled[key], oracle[key], scale),
                               oracle_step=_relative_error(oracle2[key], oracle[key], scale))
            if max(errors[key].values()) > limit:
                raise ValueError('archived solid tangent audit failed: '+name+'/'+key)
        reports[name] = errors
    return dict(directions=reports, relative_limit=limit, stiffness_nnz=int(K.nnz),
                mass_nnz=int(M.nnz), endpoint_alpha=alpha,
                fixed_cap_directions_zero=True, complex_steps=[1e-24, 1e-20])
