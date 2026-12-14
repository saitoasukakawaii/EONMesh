"""Independent finite-difference tangent checks on authenticated history arrays."""
import numpy as np

from eonmesh.fluid_momentum_jacobian import momentum_action, frozen_geometry_blocks
from eonmesh.reduced_pressure_audit import momentum_rows
from eonmesh.stabilized_continuity import bdf_rate
from eonmesh.stabilized_jacobian import pressure_action


def peak(a):
    return float(np.max(np.abs(a)))


def check_tangent(reference, cells, physical, accepted, older, faces, tags, loads,
                  *, dt, previous_dt, seed, density, viscosity, tau):
    """Check all independent directions and all actual BDF history directions."""
    controls = dict(density=density,viscosity=viscosity,tau=tau)
    x=reference+physical[:,4:7]
    rate,order=bdf_rate(physical,accepted,dt,older=older,previous_dt=previous_dt)
    args=(x,cells,physical[:,:3],physical[:,3],rate[:,:3],rate[:,4:7],faces,tags,loads)
    if order != (1 if previous_dt==0 else 2):raise ValueError('unexpected history order')
    length=float(np.linalg.svd(x[cells[:,1:]]-x[cells[:,:1]],compute_uv=False).min())
    if not np.isfinite(length) or length<=0:raise ValueError('invalid tangent length scale')
    rng=np.random.default_rng(seed)
    names=('current','velocity','pressure','velocity_rate','mesh_velocity')
    idx=(0,2,3,4,5)
    direction=lambda a,s:rng.uniform(-1,1,np.shape(a))*s
    scale=(.1*length,*[max(peak(args[i]),1e-6) for i in idx[1:]])
    dirs={k:direction(args[i],s) for k,i,s in zip(names,idx,scale)}
    base=momentum_rows(*args,**controls)
    base_scale=max(peak(v) for v in base.values())
    eps=np.finfo(float).eps
    blocks=frozen_geometry_blocks(*args,**controls)
    reports={}

    def verify(label,delta,perturb):
        act=momentum_action(*args,**controls,**{'d_'+k:v for k,v in delta.items()})
        expected=pressure_action(*args[:6],density=density,tau=tau,
                                 **{'d_'+k:v for k,v in delta.items()})
        np.testing.assert_allclose(act['pressure_rows'],expected,rtol=1e-12,atol=1e-13)
        records=[]
        for h in (1e-4,5e-5):
            rp=momentum_rows(*perturb(h),**controls);rm=momentum_rows(*perturb(-h),**controls)
            terms={}
            for k,v in act.items():
                fd=(rp[k]-rm[k])/(2*h)
                size=max(peak(v),peak(fd));err=peak(v-fd)
                bound=2e-6*size+128*eps*base_scale/h
                if not np.isfinite(err) or err>bound:
                    raise ValueError('archived fluid tangent differs: '+label+'/'+k)
                terms[k]=dict(max_abs_error=err,error_bound=bound,
                              relative_error=err/max(size,np.finfo(float).tiny))
            records.append(dict(h=h,terms=terms))
        rec=dict(finite_difference=records,max_abs_momentum_action=peak(act['momentum']),
                 max_abs_pressure_action=peak(act['pressure_rows']),
                 prior_pressure_action_max_abs_difference=peak(act['pressure_rows']-expected))
        if label in blocks:
            for row,B in blocks[label].items():
                vector=delta[label].ravel();value=B@vector;err=peak(value-act[row].ravel())
                bound=1e-12*peak(abs(B)@np.abs(vector))
                if not np.isfinite(err) or err>bound:raise ValueError('archived CSR action differs: '+label+'/'+row)
                rec[row+'_csr']=dict(max_abs_error=err,error_bound=bound,nnz=B.nnz)
        reports[label]=rec

    for k,i in zip(names,idx):
        def pert(s):
            a=list(args);a[i]=args[i]+s*dirs[k];return a
        verify(k,{k:dirs[k]},pert)

    # Directions of all THREE history fields; finite differences recompute
    # rates with the real accepted values and variable-step reference map.
    us=max(peak(physical[:,:3]),peak(accepted[:,:3]),1e-6)
    ds=max(peak(physical[:,4:7]),peak(accepted[:,4:7]),1e-6)
    ps=max(peak(physical[:,3]),1e-6)
    def history_direction(a):
        d=np.zeros_like(a)
        d[:,:3]=direction(a[:,:3],us)
        d[:,3]=direction(a[:,3],ps)
        d[:,4:7]=direction(a[:,4:7],ds)
        return d
    d,da=history_direction(physical),history_direction(accepted)
    do=None if older is None else history_direction(older)
    alpha=1/dt+(1/(dt+previous_dt) if order==2 else 0.)
    beta=-(dt+previous_dt)/(dt*previous_dt) if order==2 else -1/dt
    gamma=dt/(previous_dt*(dt+previous_dt)) if order==2 else 0.
    dr=alpha*d+beta*da+(gamma*do if order==2 else 0.)
    def chain(s):
        q=physical+s*d;a=accepted+s*da;o=None if older is None else older+s*do
        r,_=bdf_rate(q,a,dt,older=o,previous_dt=previous_dt)
        return (reference+q[:,4:7],cells,q[:,:3],q[:,3],r[:,:3],r[:,4:7],faces,tags,loads)
    verify('three_history_chain',dict(current=d[:,4:7],velocity=d[:,:3],pressure=d[:,3],
                    velocity_rate=dr[:,:3],mesh_velocity=dr[:,4:7]),chain)
    return dict(seed=seed,order=order,dt=dt,previous_dt=previous_dt,
                bdf_coefficients=[alpha,beta,gamma],nodes=len(x),cells=len(cells),directions=reports)
