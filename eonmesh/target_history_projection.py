"""Blockwise current-momentum and endpoint-pressure feasibility candidate.

Fixed target geometry, fixed full fluid boundary velocity at every layer,
and signed current momentum per unit density. Not a coupled minimum of
velocity and pressure, a native restart, or a full FSI residual solve.
"""
import numpy as np

from .target_pressure_projection import project_endpoint


def _geometry(points, cells):
    x, t = np.asarray(points, dtype=float), np.asarray(cells)
    if (x.ndim != 2 or x.shape[1:] != (3,) or not len(x) or not np.isfinite(x).all()
            or t.ndim != 2 or t.shape[1:] != (4,) or not len(t) or t.dtype.kind not in 'iu'
            or t.min() < 0 or t.max() >= len(x) or len(np.unique(t)) != len(x)):
        raise ValueError('invalid fluid Tet4 geometry')
    V = np.linalg.det(x[t[:, 1:]]-x[t[:, :1]])/6
    if not np.isfinite(V).all() or np.any(V <= 0):
        raise ValueError('nonpositive current fluid cell volume')
    faces = np.sort(t[:, [[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3), axis=1)
    faces, count = np.unique(faces, axis=0, return_counts=True)
    if np.any(count > 2) or not np.any(count == 1):
        raise ValueError('invalid fluid boundary topology')
    fixed = np.unique(faces[count == 1])
    return x, t, V, fixed


def correct_momentum(points, cells, velocity, required, absolute_scale):
    """Minimum consistent-current-mass correction, preserving all trace nodes.

    Required integral and its componentwise absolute scale are supplied by
    the authenticated source history, in physical units per unit density.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    x,t,V,fixed = _geometry(points,cells)
    u, target, scale = map(lambda a:np.asarray(a,dtype=float), (velocity,required,absolute_scale))
    if (u.shape != x.shape or target.shape != (3,) or scale.shape != (3,)
            or not all(np.isfinite(a).all() for a in (u,target,scale)) or np.any(scale < 0)
            or np.any(np.abs(target)>scale+64*np.finfo(float).eps*float(scale.max()))):
        raise ValueError('invalid velocity or source momentum')
    total = float(V.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError('invalid current fluid volume')
    # Work with dimensionless M and its consistent normalized row sums.
    n = len(x)
    lump = np.bincount(t.ravel(),weights=np.repeat(V/4,4),minlength=n)/total
    rows = np.broadcast_to(t[:,:,None],(len(t),4,4)).ravel()
    cols = np.broadcast_to(t[:,None,:],(len(t),4,4)).ravel()
    local = (V/total)[:,None,None]*(np.ones((4,4))+np.eye(4))/20
    M = coo_matrix((local.ravel(),(rows,cols)),shape=(n,n)).tocsr()
    free = np.setdiff1d(np.arange(n),fixed)
    before = V@u[t].mean(axis=1)
    h = (target-before)/total
    limit = 5e-10*scale+64*np.finfo(float).eps*float(scale.max())
    if not np.isfinite(h).all() or not np.isfinite(limit).all():
        raise ValueError('nonfinite momentum correction scale')
    out = u.copy()
    lam = np.zeros(3)
    if len(free) and np.any(h != 0):
        A = M[free][:,free].tocsc()
        try:
            direction = splu(A).solve(lump[free])
        except RuntimeError as exc:
            raise ValueError('current mass factorization failed') from exc
        denom = float(lump[free]@direction)
        if not np.isfinite(denom) or denom <= 0:
            raise ValueError('invalid current momentum Schur complement')
        lam = -h/denom
        out[free] -= direction[:,None]*lam
    if not np.isfinite(out).all():
        raise ValueError('nonfinite momentum corrected velocity')
    if not np.array_equal(out[fixed],u[fixed]):
        raise ValueError('fixed fluid trace changed')
    after = V@out[t].mean(axis=1)
    error = np.abs(after-target)
    if not np.isfinite(error).all() or np.any(error > limit):
        raise ValueError('incompatible current momentum with fixed trace')
    # Audit stationarity using the stored velocity difference. Account for
    # roundoff from subtracting a tiny correction from the original field.
    if len(free):
        A = M[free][:,free].tocsr()
        force = A@(out[free]-u[free])
        reaction = lump[free,None]*lam
        rounding = 128*np.finfo(float).eps*(abs(A)@(np.abs(out[free])+np.abs(u[free])))
        residual = force+reaction
        bound = 5e-9*(np.abs(force)+np.abs(reaction))+rounding
        if not np.isfinite(residual).all() or np.any(np.abs(residual)>bound):
            raise ValueError('current momentum KKT stationarity failed')
        stationarity = float(np.max(np.abs(residual)))
    else:
        stationarity = 0.
    denom = np.where(scale>0,scale,max(float(scale.max()),np.finfo(float).tiny))
    return out,dict(fixed_nodes=len(fixed),free_nodes=len(free),
                    momentum_before=before.tolist(),momentum_after=after.tolist(),
                    required_momentum=target.tolist(),absolute_scale=scale.tolist(),
                    max_relative_error_before=float(np.max(np.abs(before-target)/denom)),
                    max_relative_error_after=float(np.max(error/denom)),
                    max_velocity_correction=float(np.max(np.abs(out-u))),
                    max_stationarity_residual=stationarity,
                    multipliers=lam.tolist())


def project_three_layers(points,cells,regions,target,older,required,absolute_scale,dt,previous_dt,
                         *,density,tau,convection=True,reference_required=None,reference_absolute_scale=None):
    """Correct endpoint/previous/older velocity, then recompute BDF2 and pressure.

    The caller authenticates the source history and supplies its exact signed
    current integrals in endpoint, previous, older order. Input arrays stay
    unchanged; only the three fluid velocity slots and endpoint pressure vary.
    """
    x,t,r = map(np.asarray,(points,cells,regions))
    if (x.ndim!=2 or x.shape[1:]!=(3,) or not len(x) or not np.isfinite(x).all()
            or t.ndim!=2 or t.shape[1:]!=(4,) or not len(t) or t.dtype.kind not in 'iu'
            or t.min()<0 or t.max()>=len(x) or r.shape!=(len(t),)
            or r.dtype.kind not in 'iu' or not np.all(np.isin(r,(10,20))) or not np.any(r==10)):
        raise ValueError('invalid target mesh')
    schema = dict(physical=10,previous_physical=10,solid_displacement=3,previous_displacement=3)
    for state, widths in ((target,schema),(older,dict(physical=10,solid_displacement=3))):
        if set(state)!=set(widths):raise ValueError('invalid target history schema')
        for k,width in widths.items():
            a=np.asarray(state[k])
            if a.shape!=(len(x),width) or a.dtype.kind!='f' or not np.isfinite(a).all():
                raise ValueError('invalid target history field '+k)
    req,scales = map(lambda a:np.asarray(a,dtype=float),(required,absolute_scale))
    if req.shape!=(3,3) or scales.shape!=(3,3):raise ValueError('three source momentum integrals required')
    dual = reference_required is not None or reference_absolute_scale is not None
    if dual:
        ref_req,ref_scale = map(lambda a:np.asarray(a,dtype=float),(reference_required,reference_absolute_scale))
        if ref_req.shape!=(3,3) or ref_scale.shape!=(3,3):
            raise ValueError('three reference momentum integrals and scales required')
        from .dual_momentum_projection import correct_dual_momentum
    fluid=t[r==10];ids=np.unique(fluid);local=np.searchsorted(ids,fluid)
    state,old=({k:v.copy() for k,v in q.items()} for q in (target,older))
    reports={}
    for k,(label,layer) in enumerate(zip(('endpoint','previous','older'),
                                      (state['physical'],state['previous_physical'],old['physical']))):
        if dual:
            u,rec=correct_dual_momentum(x[ids],x[ids]+layer[ids,4:7],local,layer[ids,:3],
                    np.stack((ref_req[k],req[k])),np.stack((ref_scale[k],scales[k])))
        else:
            u,rec=correct_momentum(x[ids]+layer[ids,4:7],local,layer[ids,:3],req[k],scales[k])
        layer[ids,:3]=u
        if not np.array_equal(layer[ids,:3],u):raise ValueError('target cannot represent corrected velocity')
        reports[label]=rec
    result,rate,pressure=project_endpoint(x,t,r,state,old,dt,previous_dt,density=density,tau=tau,convection=convection)
    return result,old,rate,dict(momentum=reports,pressure=pressure,
                                blockwise_feasibility_only=True,native_restart_compatible=False,dual_measure_momentum=dual)
