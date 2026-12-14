"""Bounded fixed-geometry fluid history feasibility; not a native FSI restart."""
import numpy as np

from .fluid_momentum_jacobian import frozen_geometry_blocks
from .reduced_pressure_audit import momentum_rows, conforming_rows
from .stabilized_continuity import bdf_rate
from .target_history_projection import _geometry


class FluidFeasibilityError(ValueError):
    """No accepted candidate within the bounded algebraic solve."""


def solve_history(reference, cells, layers, faces, tags, loads, solid_end_nodes,
                  required, absolute_scale, dt, previous_dt, *, density, viscosity, tau,
                  inlet_tag=1, pressure_tags=(2,), radius=.02, max_iterations=8):
    """Solve pure-fluid momentum and all pressure rows, preserving six integrals/layer.

    layers: endpoint, previous, older, each [u(3),p,d(3)] in fluid local order.
    required/absolute_scale: (3,2,3) signed source integrals and absolute
    scales, in reference/current order. Baseline must already pass both.
    Full boundary velocity, all geometry, older pressures, and external
    traction remain fixed. No pressure mean constraint is imposed: the
    natural traction makes pressure constants observable in momentum.
    The bounded serial solve uses normalized nullspace coordinates; radius
    limits their aggregate L2 displacement from the original candidate.
    Raises on failure rather than returning an unqualified iterate.
    """
    X,t,V0,fixed=_geometry(reference,cells)
    n=len(X)
    if n>256 or len(t)>512:raise ValueError('bounded fluid history reference size exceeded')
    q,req,scale=map(lambda v:np.asarray(v,dtype=float),(layers,required,absolute_scale))
    if (q.shape!=(3,n,7) or req.shape!=(3,2,3) or scale.shape!=req.shape
            or not all(np.isfinite(v).all() for v in (q,req,scale)) or np.any(scale<0)
            or not np.isfinite([dt,previous_dt,radius]).all() or dt<=0 or previous_dt<=0
            or not 0<radius<=.1 or type(max_iterations) is not int or not 1<=max_iterations<=20):
        raise ValueError('invalid bounded fluid history controls or fields')
    if set(loads)!=set(pressure_tags):raise ValueError('natural pressure loads differ from tags')
    rows=conforming_rows(t,faces,tags,solid_end_nodes,inlet_tag=inlet_tag,pressure_tags=list(pressure_tags))
    pure=rows['pure_free_velocity'];mr=(3*pure[:,None]+np.arange(3)).ravel()
    if not len(mr):raise ValueError('no pure-fluid free momentum rows')
    free=np.setdiff1d(np.arange(n),fixed)
    if not len(free):raise ValueError('no free history velocity nodes')
    eps=np.finfo(float).eps
    floor=64*eps*scale.max(axis=2)[:,:,None]
    if np.any(np.abs(req)>scale+floor):raise ValueError('invalid source momentum scale')
    limits=5e-10*scale+floor
    x=X+q[:,:,4:7];vol=[];Z=[];ranks=[];ratios=[];us=[]
    for k in range(3):
        _,_,V,_=_geometry(x[k],t)
        measures=np.stack((V0,V));vol.append(measures)
        C=np.stack([np.bincount(t.ravel(),weights=np.repeat(v/(4*v.sum()),4),minlength=n) for v in measures])
        _,s,vt=np.linalg.svd(C[:,free],full_matrices=True)
        rank=int(np.count_nonzero(s>64*eps*max(C[:,free].shape)*s[0]))
        B=np.zeros((n,len(free)-rank));B[free]=vt[rank:].T
        u=max(float(np.max(np.abs(q[k,:,:3]))),1e-6);us.append(u)
        Z.append(np.kron(B,np.eye(3))*u);ranks.append(rank)
        ratios.append(float(s[-1]/s[0]))
    vol=np.asarray(vol)
    def integrals(a):
        return np.stack([v@z[t,:3].mean(axis=1) for v,z in zip(vol,a)])
    if np.any(np.abs(integrals(q)-req)>limits):raise ValueError('baseline dual momentum not qualified')
    ps=max(float(np.max(np.abs(q[0,:,3]))),1e-6)
    starts=np.cumsum([0]+[z.shape[1] for z in Z]);size=int(starts[-1]+n)
    alpha=1/dt+1/(dt+previous_dt);beta=-(dt+previous_dt)/(dt*previous_dt);gamma=dt/(previous_dt*(dt+previous_dt))
    controls=dict(density=density,viscosity=viscosity,tau=tau)
    def evaluate(y,jac=False):
        a=q.copy()
        for k in range(3):a[k,:,:3]+=(Z[k]@y[starts[k]:starts[k+1]]).reshape(n,3)
        a[0,:,3]+=ps*y[starts[-1]:]
        rate,order=bdf_rate(a[0],a[1],dt,older=a[2],previous_dt=previous_dt)
        if order!=2:raise ValueError('endpoint BDF2 required')
        args=(x[0],t,a[0,:,:3],a[0,:,3],rate[:,:3],rate[:,4:7],faces,tags,loads)
        r=momentum_rows(*args,**controls)
        F=np.r_[r['momentum'].ravel()[mr],r['pressure_rows']]
        if not jac:return F,a,rate
        B=frozen_geometry_blocks(*args,**controls);mat=[]
        for key in ('momentum','pressure_rows'):
            T=B['velocity_rate'][key]
            block=np.column_stack(((B['velocity'][key]+alpha*T)@Z[0],beta*(T@Z[1]),gamma*(T@Z[2]),B['pressure'][key].toarray()*ps))
            mat.append(block[mr] if key=='momentum' else block)
        return F,np.vstack(mat)
    def peaks(F):return [float(np.max(np.abs(F[:len(mr)]))),float(np.max(np.abs(F[len(mr):])))]
    y=np.zeros(size);initial,J=evaluate(y,True)
    # One fixed family scaling based on the initial normalized-coordinate
    # tangent. Acceptance always uses the original physical residual units.
    weight=np.r_[np.full(len(mr),max(float(np.max(np.abs(J[:len(mr)]))),1e-12)),
                 np.full(n,max(float(np.max(np.abs(J[len(mr):]))),1e-12))]
    atol=1e-12;records=[]
    for k in range(max_iterations+1):
        F,J=evaluate(y,True);f=F/weight;norm=float(np.linalg.norm(f))
        U,s,vt=np.linalg.svd(J/weight[:,None],full_matrices=False)
        rank=int(np.count_nonzero(s>64*eps*max(J.shape)*s[0]))
        item=dict(iteration=k,row_peaks=peaks(F),scaled_residual_l2=norm,rank=rank,
                  largest_singular=float(s[0]),smallest_retained=float(s[rank-1]) if rank else 0.,
                  unresolved_linearized_l2=float(np.linalg.norm(f-U[:,:rank]@(U[:,:rank].T@f))),
                  correction_l2=float(np.linalg.norm(y)))
        records.append(item)
        if max(item['row_peaks'])<=atol:break
        if k==max_iterations or not rank:raise FluidFeasibilityError('bounded fluid history residual not converged')
        step=-vt[:rank].T@((U[:,:rank].T@f)/s[:rank])
        if not np.isfinite(step).all():raise FluidFeasibilityError('nonfinite fluid history step')
        for j in range(16):
            fac=2.**-j;trial=y+fac*step
            if np.linalg.norm(trial)>radius:continue
            nxt,_,_=evaluate(trial)
            if np.linalg.norm(nxt/weight)<norm:
                y=trial;item['accepted_step_factor']=fac;break
        else:raise FluidFeasibilityError('no residual-decreasing step inside correction radius')
    F,a,rate=evaluate(y)
    err=np.abs(integrals(a)-req)
    if (np.any(err>limits) or not np.array_equal(a[:,fixed,:3],q[:,fixed,:3])
            or not np.array_equal(a[:,:,4:7],q[:,:,4:7]) or not np.array_equal(a[1:,:,3],q[1:,:,3])
            or np.linalg.norm(y)>radius or max(peaks(F))>atol):
        raise FluidFeasibilityError('final physical history audit failed')
    denom=np.where(scale>0,scale,np.maximum(scale.max(axis=2)[:,:,None],np.finfo(float).tiny))
    return a,rate,dict(initial_row_peaks=peaks(initial),final_row_peaks=peaks(F),residual_atol=atol,
                       rows=int(len(F)),variables=size,fixed_nodes=len(fixed),pure_free_nodes=len(pure),
                       integral_ranks=ranks,integral_singular_ratios=ratios,
                       integral_max_relative_error=np.max(err/denom,axis=2).tolist(),
                       velocity_max_change=np.max(np.abs(a[:,:,:3]-q[:,:,:3]),axis=(1,2)).tolist(),
                       velocity_scales=us,pressure_scale=ps,pressure_max_change=float(np.max(np.abs(a[0,:,3]-q[0,:,3]))),
                       pressure_mean_not_fixed=True,correction_radius=radius,iterations=records,
                       row_family_scales=[float(weight[0]),float(weight[-1])],
                       pure_fluid_and_pressure_feasible=True,native_restart_compatible=False,
                       full_fsi_residual_verified=False)
