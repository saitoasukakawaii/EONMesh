"""Bounded rank and history-compression diagnostics for fluid feasibility.

Numerical local ranks, not a global infeasibility or uniqueness proof.
No candidate modification and no native restart publication.
"""
import numpy as np

from .fluid_momentum_jacobian import frozen_geometry_blocks
from .reduced_pressure_audit import conforming_rows, momentum_rows
from .stabilized_continuity import bdf_rate
from .target_history_projection import _geometry


def _svd(A):
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    cut=64*np.finfo(float).eps*max(A.shape)*(s[0] if len(s) else 0.)
    rank=int(np.count_nonzero(s>cut))
    return U,s,Vt,cut,rank


def _rank_step(A,f):
    U,s,Vt,cut,r=_svd(A)
    unresolved=f-U[:,:r]@(U[:,:r].T@f)
    step=-Vt[:r].T@((U[:,:r].T@f)/s[:r])
    return step,dict(rows=A.shape[0],variables=A.shape[1],rank=r,
                    left_nullity=A.shape[0]-r,right_nullity=A.shape[1]-r,
                    cutoff=float(cut),largest=float(s[0]) if len(s) else 0.,
                    smallest_retained=float(s[r-1]) if r else None,
                    retained_condition=float(s[0]/s[r-1]) if r else None,
                    rank_sweep=[int(np.count_nonzero(s>cut*k)) for k in (.1,1.,10.,100.)],
                    residual_l2=float(np.linalg.norm(f)),
                    unresolved_l2=float(np.linalg.norm(unresolved)),
                    step_l2=float(np.linalg.norm(step)))


def history_rate_basis(H):
    """Orthonormal row-space basis for normalized previous/older coordinates."""
    H=np.asarray(H,dtype=float)
    if H.ndim!=2 or not H.size or not np.isfinite(H).all():
        raise ValueError('invalid historical rate map')
    _,s,Vt,cut,r=_svd(H)
    Q=Vt[:r].T.copy()
    err=float(np.linalg.norm(H-(H@Q)@Q.T))
    return Q,dict(rows=H.shape[0],variables=H.shape[1],rank=r,
                  invisible_directions=H.shape[1]-r,cutoff=float(cut),
                  singular_values=s.tolist(),reconstruction_error=err,
                  rank_sweep=[int(np.count_nonzero(s>cut*k)) for k in (.1,1.,10.,100.)])


def diagnose_history(reference,cells,baseline,solution,faces,tags,loads,solid_end_nodes,
                     dt,previous_dt,*,density,viscosity,tau,inlet_tag=1,pressure_tags=(2,)):
    """Audit baseline/final tangents in the same normalized coordinate space.

    Compress only historical directions invisible to endpoint BDF2 rate;
    endpoint velocity and pressure variables are retained. Endpoint-only
    least-squares obstruction is local, not proof of nonlinear infeasibility.
    """
    X,t,V0,fixed=_geometry(reference,cells);n=len(X)
    q,a=map(lambda v:np.asarray(v,dtype=float),(baseline,solution))
    if (n>256 or len(t)>512 or q.shape!=(3,n,7) or a.shape!=q.shape
            or not np.isfinite(q).all() or not np.isfinite(a).all()
            or not np.isfinite([dt,previous_dt]).all() or min(dt,previous_dt)<=0
            or set(loads)!=set(pressure_tags)):
        raise ValueError('invalid rank diagnostic fields or controls')
    if (not np.array_equal(q[:,:,4:7],a[:,:,4:7])
            or not np.array_equal(q[:,fixed,:3],a[:,fixed,:3])
            or not np.array_equal(q[1:,:,3],a[1:,:,3])):
        raise ValueError('diagnostic candidate changed frozen fields')
    rows=conforming_rows(t,faces,tags,solid_end_nodes,inlet_tag=inlet_tag,pressure_tags=list(pressure_tags))
    mr=(3*rows['pure_free_velocity'][:,None]+np.arange(3)).ravel()
    free=np.setdiff1d(np.arange(n),fixed)
    if not len(mr) or not len(free):raise ValueError('no free diagnostic rows or nodes')
    Z=[];measure_ranks=[];coordinate_errors=[];coordinates=[]
    for k in range(3):
        _,_,V,_=_geometry(X+q[k,:,4:7],t)
        C=np.stack([np.bincount(t.ravel(),weights=np.repeat(v/(4*v.sum()),4),minlength=n) for v in (V0,V)])
        _,s,vt=np.linalg.svd(C[:,free],full_matrices=True)
        rank=int(np.count_nonzero(s>64*np.finfo(float).eps*max(C[:,free].shape)*s[0]))
        B=np.zeros((n,len(free)-rank));B[free]=vt[rank:].T
        scale=max(float(np.max(np.abs(q[k,:,:3]))),1e-6)
        basis=np.kron(B,np.eye(3))*scale;Z.append(basis);measure_ranks.append(rank)
        d=(a[k,:,:3]-q[k,:,:3]).ravel();y=basis.T@d/scale**2
        coordinate_errors.append(float(np.linalg.norm(d-basis@y)));coordinates.append(y)
    if not Z[1].shape[1]+Z[2].shape[1]:raise ValueError('no older history directions')
    ps=max(float(np.max(np.abs(q[0,:,3]))),1e-6)
    alpha=1/dt+1/(dt+previous_dt);beta=-(dt+previous_dt)/(dt*previous_dt);gamma=dt/(previous_dt*(dt+previous_dt))
    H=np.column_stack((beta*Z[1],gamma*Z[2]));Q,hist=history_rate_basis(H)
    old_coords=np.r_[coordinates[1],coordinates[2]]
    hist['solution_invisible_coordinate_l2']=float(np.linalg.norm(old_coords-Q@(Q.T@old_coords)))
    hist['solution_history_coordinate_l2']=float(np.linalg.norm(old_coords))
    ctrl=dict(density=density,viscosity=viscosity,tau=tau);weight=None;cases={}
    for label,state in (('baseline',q),('solution',a)):
        rate,order=bdf_rate(state[0],state[1],dt,older=state[2],previous_dt=previous_dt)
        if order!=2:raise ValueError('BDF2 rank audit required')
        args=(X+state[0,:,4:7],t,state[0,:,:3],state[0,:,3],rate[:,:3],rate[:,4:7],faces,tags,loads)
        r=momentum_rows(*args,**ctrl);B=frozen_geometry_blocks(*args,**ctrl)
        F=np.r_[r['momentum'].ravel()[mr],r['pressure_rows']];parts=[]
        for key in ('momentum','pressure_rows'):
            T=B['velocity_rate'][key]
            M=np.column_stack(((B['velocity'][key]+alpha*T)@Z[0],T@H,B['pressure'][key].toarray()*ps))
            parts.append(M[mr] if key=='momentum' else M)
        J=np.vstack(parts)
        if weight is None:weight=np.r_[np.full(len(mr),max(float(np.max(np.abs(J[:len(mr)]))),1e-12)),np.full(n,max(float(np.max(np.abs(J[len(mr):]))),1e-12))]
        J=J/weight[:,None];f=F/weight
        m=Z[0].shape[1];end=m+H.shape[1];Jo=J[:,m:end]
        Jc=np.column_stack((J[:,:m],Jo@Q,J[:,end:]))
        step,full=_rank_step(J,f);sc,compressed=_rank_step(Jc,f)
        _,endpoint=_rank_step(np.column_stack((J[:,:m],J[:,end:])),f)
        lifted=np.r_[sc[:m],Q@sc[m:m+Q.shape[1]],sc[m+Q.shape[1]:]]
        left=np.r_[np.zeros(len(mr)),np.ones(n)/np.sqrt(n)]
        # Family row scaling is constant over the pressure tests.
        norm=max(float(np.linalg.norm(J)),np.finfo(float).tiny)
        cases[label]=dict(full=full,compressed=compressed,endpoint_only=endpoint,
                         constant_test_left_action_relative=float(np.linalg.norm(left@J)/norm),
                         historical_null_action_relative=float(np.linalg.norm(Jo-(Jo@Q)@Q.T)/norm),
                         compressed_gram_relative_error=float(np.linalg.norm(J@J.T-Jc@Jc.T)/max(np.linalg.norm(J@J.T),np.finfo(float).tiny)),
                         lifted_step_difference_l2=float(np.linalg.norm(step-lifted)),
                         lifted_step_relative_difference=float(np.linalg.norm(step-lifted)/max(np.linalg.norm(step),np.finfo(float).tiny)))
    return dict(measure_ranks=measure_ranks,free_nodes=len(free),history_rate_map=hist,
                solution_coordinate_reconstruction_errors=coordinate_errors,
                solution_normalized_correction_l2=float(np.linalg.norm(np.concatenate((*coordinates,(a[0,:,3]-q[0,:,3])/ps)))),
                row_family_scales=[float(weight[0]),float(weight[-1])],cases=cases,
                local_rank_only=True,native_restart_compatible=False)
