"""Manufactured perturbation/recovery audit of authenticated solid endpoints.

The original accepted checkpoint is a reference answer, not a new
projected target or a freshly solved physical case.
"""
import numpy as np

from eonmesh.solid_endpoint_feasibility import SolidFeasibilityError, solve_endpoint
from tests.solid_dynamics_oracle import quadrature_rows


def audit_repair(X, t, d, v, pd, pv, dt, *, od, ov, previous_dt, pure, material):
    length = float(np.max(np.ptp(X, axis=0)))
    speed = length/dt
    fixed = np.setdiff1d(np.arange(len(X)), pure)
    hist = dict(older_displacement=od, older_velocity=ov, previous_dt=previous_dt)
    oracle_hist = dict(older_d=od, older_v=ov, previous_dt=previous_dt)
    cfg = dict(free_nodes=pure, displacement_scale=length, velocity_scale=speed,
               radius=.005, momentum_atol=1e-12, kinematic_atol=1e-12,
               **hist, **material)
    a, b, noop = solve_endpoint(X, t, d, v, pd, pv, dt, **cfg)
    np.testing.assert_array_equal(a, d)
    np.testing.assert_array_equal(b, v)
    if noop['correction_l2'] != 0.:
        raise ValueError('accepted solid endpoint was unnecessarily modified')
    rng = np.random.default_rng(58301)
    perturb_d, perturb_v = (rng.standard_normal((len(pure), 3)) for _ in range(2))
    # Fixed trace and all previous/older fields remain untouched.
    perturbed_d, perturbed_v = d.copy(), v.copy()
    perturbed_d[pure] += 1e-5*length*perturb_d/np.linalg.norm(perturb_d)
    perturbed_v[pure] += 1e-5*speed*perturb_v/np.linalg.norm(perturb_v)
    old_d, old_v = perturbed_d.copy(), perturbed_v.copy()
    inputs = [q for q in (d, v, pd, pv, od, ov) if q is not None]
    saved = [q.copy() for q in inputs]
    a, b, report = solve_endpoint(X, t, perturbed_d, perturbed_v, pd, pv, dt, **cfg)
    np.testing.assert_array_equal(perturbed_d, old_d)
    np.testing.assert_array_equal(perturbed_v, old_v)
    for q, before in zip(inputs, saved):
        np.testing.assert_array_equal(q, before)
    np.testing.assert_array_equal(a[fixed], d[fixed])
    np.testing.assert_array_equal(b[fixed], v[fixed])
    independent = quadrature_rows(X, t, a, b, pd, pv, dt,
                                  **oracle_hist, **material)
    oracle_momentum = float(np.max(np.abs(independent['residual'][pure])))
    oracle_kinematic = float(np.max(np.abs(independent['displacement_rate']-b)))
    recovery = float(np.linalg.norm(np.r_[((a-d)/length).ravel(), ((b-v)/speed).ravel()]))
    if (not np.isfinite([oracle_momentum, oracle_kinematic, recovery]).all()
            or oracle_momentum > 2e-12 or oracle_kinematic > 2e-12
            or independent['cell_J'].min() < report['minimum_jacobian']
            or recovery > 1e-6 or report['initial_momentum_max_abs'] <= 1e-12):
        raise ValueError('independent manufactured solid recovery audit failed')
    try:
        solve_endpoint(X, t, perturbed_d, perturbed_v, pd, pv, dt,
                       **dict(cfg, radius=1e-12))
    except SolidFeasibilityError:
        pass
    else:
        raise ValueError('unreasonably small correction radius accepted')
    return dict(report, independent_momentum_max_abs=oracle_momentum,
                independent_kinematic_max_abs=oracle_kinematic,
                normalized_recovery_error=recovery,
                normalized_recovery_limit=1e-6, independent_row_limit=2e-12,
                accepted_endpoint_exact_noop=True, tiny_radius_rejected=True,
                manufactured_perturbation_only=True)
