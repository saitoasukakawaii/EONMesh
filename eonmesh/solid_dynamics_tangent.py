"""Reference Tet4 solid tangents and fixed-history endpoint chain rule.

Uncondensed node-major rows. Reference geometry, material and histories are
fixed. No external loads, interface slot mapping or ALE terms are included.
"""
import numpy as np

from .solid_dynamics import _geometry, history_rows, solid_rows
from .stabilized_continuity import _array, bdf_rate


def _prepare(reference, cells, displacement, young, poisson, density, law):
    X, t, V, g = _geometry(reference, cells)
    d = _array(displacement, 'solid displacement')
    z = np.zeros_like(X)
    rows = solid_rows(X, t, d, z, z, young=young, poisson=poisson,
                      density=density, law=law)
    mu = float(young)/(2*(1+float(poisson)))
    lam = float(young)*float(poisson)/((1+float(poisson))*(1-2*float(poisson)))
    if law == 'linear':
        A = g
        c = np.full(len(t), mu)
    else:
        H = np.einsum('eai,eaj->eij', d[t]-d[t[:, :1]], g)
        FiT = np.linalg.inv(np.eye(3)+H).transpose(0, 2, 1)
        A = np.einsum('eij,eaj->eai', FiT, g)
        c = mu-lam*np.log(rows['cell_J'])
    return X, t, V, g, A, c, mu, lam, float(density)


def _direction(value, X, name):
    d = np.zeros_like(X) if value is None else _array(value, name)
    if d.shape != X.shape:
        raise ValueError('invalid '+name+' shape')
    return d


def solid_action(reference, cells, displacement, *, young, poisson, density,
                 law='neo_hookean', d_displacement=None, d_acceleration=None):
    """Analytic partials K delta_d and M delta_a; no sparse allocation."""
    X, t, V, g, A, c, mu, lam, rho = _prepare(
        reference, cells, displacement, young, poisson, density, law)
    dd = _direction(d_displacement, X, 'displacement direction')[t]
    da = _direction(d_acceleration, X, 'acceleration direction')[t]
    # Difference form removes rigid translations exactly.
    dd = dd-dd[:, :1]
    H = np.einsum('eai,eaj->eij', dd, g)
    B = np.einsum('eai,eaj->eij', dd, A)
    internal = V[:, None, None]*(
        mu*np.einsum('eij,eaj->eai', H, g)
        +lam*np.trace(B, axis1=1, axis2=2)[:, None, None]*A
        +c[:, None, None]*np.einsum('eji,eaj->eai', B, A))
    inertia = (rho*V/20)[:, None, None]*(da+da.sum(axis=1, keepdims=True))
    def assemble(local):
        result = np.zeros_like(X)
        np.add.at(result, t.ravel(), local.reshape(-1, 3))
        return result
    i, m = assemble(internal), assemble(inertia)
    result = dict(internal=i, inertia=m, residual=i+m)
    if any(not np.isfinite(q).all() for q in result.values()):
        raise ValueError('nonfinite solid tangent')
    return result


def solid_blocks(reference, cells, displacement, *, young, poisson, density,
                 law='neo_hookean'):
    """Return CSR partials K and M (optional SciPy; no dense global matrix)."""
    from scipy.sparse import coo_matrix, csr_matrix
    X, t, V, g, A, c, mu, lam, rho = _prepare(
        reference, cells, displacement, young, poisson, density, law)
    shape = (3*len(X),)*2
    K, M = csr_matrix(shape), csr_matrix(shape)
    eye = np.eye(3)
    for start in range(0, len(t), 2048):
        s = slice(start, start+2048)
        a, q = A[s], g[s]
        gram = np.einsum('eaj,ebj->eab', q, q)
        # Entries K[a,i,b,k] = V*(mu*I[i,k]*(g[a] dot g[b])
        # + lambda*A[a,i]*A[b,k] + c*A[a,k]*A[b,i]).
        k = V[s, None, None, None, None]*(
            mu*np.einsum('eab,ik->eaibk', gram, eye)
            +lam*np.einsum('eai,ebk->eaibk', a, a)
            +c[s, None, None, None, None]*np.einsum('eak,ebi->eaibk', a, a))
        m = (rho*V[s]/20)[:, None, None, None, None]*np.einsum(
            'ab,ik->aibk', np.ones((4, 4))+np.eye(4), eye)[None]
        ids = (3*t[s, :, None]+np.arange(3)).reshape(-1, 12)
        rr = np.broadcast_to(ids[:, :, None], (len(ids), 12, 12)).ravel()
        cc = np.broadcast_to(ids[:, None, :], (len(ids), 12, 12)).ravel()
        K += coo_matrix((k.ravel(), (rr, cc)), shape=shape).tocsr()
        M += coo_matrix((m.ravel(), (rr, cc)), shape=shape).tocsr()
    for mat in (K, M):
        mat.eliminate_zeros()
        if not np.isfinite(mat.data).all():
            raise ValueError('nonfinite assembled solid tangent')
    return dict(displacement=K, acceleration=M)


def history_action(reference, cells, displacement, velocity, accepted_displacement,
                   accepted_velocity, dt, *, older_displacement=None,
                   older_velocity=None, previous_dt=0., young, poisson, density,
                   law='neo_hookean', d_displacement=None, d_velocity=None):
    """Endpoint action of (momentum, d_dot-v), holding accepted histories fixed."""
    rows = history_rows(reference, cells, displacement, velocity, accepted_displacement,
                        accepted_velocity, dt, older_displacement=older_displacement,
                        older_velocity=older_velocity, previous_dt=previous_dt,
                        young=young, poisson=poisson, density=density, law=law)
    X = _array(reference, 'reference coordinates')
    dd = _direction(d_displacement, X, 'displacement direction')
    dv = _direction(d_velocity, X, 'velocity direction')
    z = np.zeros_like(X)
    older = z if rows['time_order'] == 2 else None
    dr, order = bdf_rate(dd, z, dt, older=older, previous_dt=previous_dt)
    da, _ = bdf_rate(dv, z, dt, older=older, previous_dt=previous_dt)
    out = solid_action(X, cells, displacement, young=young, poisson=poisson,
                       density=density, law=law, d_displacement=dd, d_acceleration=da)
    out.update(kinematic_residual=dr-dv, displacement_rate=dr, acceleration=da,
               time_order=order)
    if any(not np.isfinite(q).all() for q in out.values() if isinstance(q, np.ndarray)):
        raise ValueError('nonfinite solid history tangent')
    return out
