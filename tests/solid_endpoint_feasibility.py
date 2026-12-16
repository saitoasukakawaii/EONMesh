"""Validation fixture for manufactured recovery on archived solid endpoints.

This is a local algebraic feasibility operator, not a coupled FSI restart.
The caller must audit the pure-solid free node set against the actual
domain/constraint map. All other nodal displacement and velocity stay fixed.
"""
import numpy as np

from eonmesh.solid_dynamics import history_rows
from eonmesh.solid_dynamics_tangent import solid_blocks
from eonmesh.stabilized_continuity import _array, _positive, bdf_rate


class SolidFeasibilityError(ValueError):
    """No qualified endpoint candidate was obtained."""


def solve_endpoint(reference, cells, displacement, velocity,
                   accepted_displacement, accepted_velocity, dt, *,
                   free_nodes, displacement_scale, velocity_scale,
                   older_displacement=None, older_velocity=None, previous_dt=0.,
                   young, poisson, density, law='neo_hookean',
                   radius=.02, momentum_atol=1e-12, kinematic_atol=1e-12,
                   minimum_jacobian=1e-8, max_iterations=12):
    """Return (displacement, velocity, receipt), or raise without a candidate.

    Histories and reference mesh are immutable. All physical rows on
    free_nodes must satisfy momentum; kinematics must hold at every node.
    The caller supplies dimensional displacement/velocity scales and an
    audited list of unconstrained, nonshared pure-solid nodes.
    The aggregate Euclidean norm of the two scaled endpoint corrections
    must not exceed radius. No conservation, shared momentum, ALE,
    external solid load or native restart qualification is implied.
    """
    import warnings
    from scipy.sparse.linalg import MatrixRankWarning, spsolve

    X = _array(reference, 'reference coordinates')
    d0 = _array(displacement, 'endpoint displacement')
    v0 = _array(velocity, 'endpoint velocity')
    if X.ndim != 2 or X.shape[1:] != (3,) or d0.shape != X.shape or v0.shape != X.shape:
        raise ValueError('invalid solid endpoint fields')
    nodes = np.asarray(free_nodes)
    if (nodes.ndim != 1 or not len(nodes) or nodes.dtype.kind not in 'iu'
            or np.any(nodes < 0) or np.any(nodes >= len(X))
            or len(np.unique(nodes)) != len(nodes)):
        raise ValueError('invalid pure-solid free nodes')
    nodes = np.sort(nodes).astype(np.intp)
    fixed = np.setdiff1d(np.arange(len(X)), nodes)
    dofs = (3*nodes[:, None]+np.arange(3)).ravel()
    ds = _positive(displacement_scale, 'displacement scale')
    vs = _positive(velocity_scale, 'velocity scale')
    rad = _positive(radius, 'correction radius')
    mtol = _positive(momentum_atol, 'momentum absolute tolerance')
    ktol = _positive(kinematic_atol, 'kinematic absolute tolerance')
    jmin = _positive(minimum_jacobian, 'minimum deformation Jacobian')
    if rad > .1 or type(max_iterations) is not int or not 1 <= max_iterations <= 30:
        raise ValueError('invalid bounded solid endpoint controls')

    material = dict(young=young, poisson=poisson, density=density, law=law)
    hist = dict(older_displacement=older_displacement,
                older_velocity=older_velocity, previous_dt=previous_dt)

    def rows(d, v):
        return history_rows(X, cells, d, v, accepted_displacement,
                            accepted_velocity, dt, **hist, **material)

    initial = rows(d0, v0)
    one, order = bdf_rate(1., 0., dt, older=0., previous_dt=previous_dt)
    alpha = float(one)
    if alpha <= 0 or alpha > np.sqrt(np.finfo(float).max):
        raise ValueError('invalid endpoint rate coefficient')
    if order != initial['time_order']:
        raise ValueError('solid endpoint time order differs')

    def peak(a):
        return float(np.max(np.abs(a), initial=0.))

    def correction(d, v):
        with np.errstate(over='ignore', invalid='ignore'):
            return float(np.linalg.norm(np.r_[(d[nodes]-d0[nodes]).ravel()/ds,
                                              (v[nodes]-v0[nodes]).ravel()/vs]))

    def check_geometry(r):
        return float(r['cell_J'].min()) >= jmin

    if not check_geometry(initial):
        raise SolidFeasibilityError('initial deformation Jacobian below limit')
    if peak(initial['kinematic_residual'][fixed]) > ktol:
        raise SolidFeasibilityError('fixed trace is kinematically incompatible')

    def evaluate(d):
        rate, _ = bdf_rate(d, accepted_displacement, dt,
                           older=older_displacement, previous_dt=previous_dt)
        v = v0.copy()
        v[nodes] = rate[nodes]
        r = rows(d, v)
        return v, r, correction(d, v)

    d, v, r, norm = d0.copy(), v0.copy(), initial, 0.
    records = []
    if peak(initial['residual'][nodes]) > mtol or peak(initial['kinematic_residual']) > ktol:
        # Weighted closest point on the affine endpoint kinematic constraint:
        # minimize ||delta d/ds||^2 + ||delta v/vs||^2 subject to
        # alpha delta d - delta v = -r_kin.
        a = alpha*ds
        den = float(np.hypot(a, vs))
        if not np.isfinite(den) or den <= 0:
            raise ValueError('invalid scaled kinematic coefficient')
        d[nodes] -= ds*(a/den)*(initial['kinematic_residual'][nodes]/den)
        try:
            v, r, norm = evaluate(d)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise SolidFeasibilityError('initial kinematic projection invalid') from exc
        if not np.isfinite(norm) or norm > rad or not check_geometry(r):
            raise SolidFeasibilityError('initial kinematic projection outside acceptance bounds')

    row_scale = max(peak(r['residual'][nodes]), mtol)
    for k in range(max_iterations+1):
        f = r['residual'][nodes].ravel()
        merit = float(np.linalg.norm(f/row_scale))
        record = dict(iteration=k, momentum_max_abs=peak(f),
                      kinematic_max_abs=peak(r['kinematic_residual']),
                      scaled_residual_l2=merit, correction_l2=norm,
                      min_J=float(r['cell_J'].min()))
        records.append(record)
        if record['momentum_max_abs'] <= mtol and record['kinematic_max_abs'] <= ktol:
            break
        if k == max_iterations or not np.isfinite(merit):
            raise SolidFeasibilityError('pure-solid endpoint residual not converged')

        # Eliminate the endpoint velocity through d_dot=v. With accepted
        # histories fixed, the reduced physical tangent is K+alpha^2 M.
        blocks = solid_blocks(X, cells, d, **material)
        tangent = (blocks['displacement']+alpha*alpha*blocks['acceleration'])[dofs][:, dofs]
        if not np.isfinite(tangent.data).all():
            raise SolidFeasibilityError('nonfinite reduced solid tangent')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', MatrixRankWarning)
                step = spsolve(tangent.tocsc(), -f)
        except (MatrixRankWarning, RuntimeError, ValueError) as exc:
            raise SolidFeasibilityError('reduced solid tangent solve failed') from exc
        if not np.isfinite(step).all():
            raise SolidFeasibilityError('nonfinite reduced solid Newton step')
        for j in range(24):
            factor = 2.**-j
            trial = d.copy()
            trial[nodes] += factor*step.reshape(-1, 3)
            try:
                tv, tr, tn = evaluate(trial)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if not np.isfinite(tn) or tn > rad or not check_geometry(tr):
                continue
            next_merit = float(np.linalg.norm(tr['residual'][nodes].ravel()/row_scale))
            if np.isfinite(next_merit) and next_merit < merit:
                d, v, r, norm = trial, tv, tr, tn
                record['accepted_step_factor'] = factor
                break
        else:
            raise SolidFeasibilityError('no residual-decreasing solid step within bounds')

    # Rebuild physical rows from the actual returned fields rather than
    # trusting the reduced linear solve or a stale trial residual.
    final = rows(d, v)
    norm = correction(d, v)
    if (not np.isfinite(norm) or norm > rad or not check_geometry(final)
            or peak(final['residual'][nodes]) > mtol
            or peak(final['kinematic_residual']) > ktol
            or not np.array_equal(d[fixed], d0[fixed])
            or not np.array_equal(v[fixed], v0[fixed])):
        raise SolidFeasibilityError('final pure-solid endpoint audit failed')
    return d, v, dict(
        time_order=order, endpoint_alpha=alpha,
        pure_free_nodes=int(len(nodes)), fixed_nodes=int(len(fixed)),
        initial_momentum_max_abs=peak(initial['residual'][nodes]),
        final_momentum_max_abs=peak(final['residual'][nodes]),
        initial_kinematic_max_abs=peak(initial['kinematic_residual']),
        final_kinematic_max_abs=peak(final['kinematic_residual']),
        momentum_atol=mtol, kinematic_atol=ktol,
        min_J=float(final['cell_J'].min()), minimum_jacobian=jmin,
        correction_l2=norm, correction_radius=rad,
        displacement_scale=ds, velocity_scale=vs,
        iterations=records, fixed_trace_preserved=True,
        histories_modified=False, pure_solid_endpoint_feasible=True,
        momentum_integral_preservation_verified=False,
        full_fsi_residual_verified=False, native_restart_compatible=False)
