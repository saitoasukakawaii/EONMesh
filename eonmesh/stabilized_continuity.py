"""Independent fixed-tau affine Tet4/P1-P1 ALE pressure-row reconstruction.

Inputs are explicit accepted fields and time derivatives in SI units.
No solver residual is called, and no pressure/velocity correction is made.
This module does not model dynamic stabilization, RCR reduced rows, or
generalized-alpha stage/history reconstruction.
"""
import numpy as np


def _array(value,name):
    a=np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("invalid "+name)
    return a.astype(float)


def _positive(value,name,*,zero=False):
    a=_array(value,name)
    if a.shape!=() or (a<0 if zero else a<=0):
        raise ValueError("invalid "+name)
    return float(a)


def bdf_rate(current,accepted,dt,*,older=None,previous_dt=0.):
    """BE startup or variable-step BDF2, matching the solver reference map.

    accepted is the immediately preceding state; older is the state before
    that. previous_dt is the previously accepted step, not the next dt.
    """
    u,v=_array(current,"current state"),_array(accepted,"accepted history")
    h=_positive(dt,"dt")
    previous_h=_positive(previous_dt,"previous dt",zero=True)
    if u.shape!=v.shape:
        raise ValueError("time history shape differs")
    if previous_h==0:
        reference=v;effective=h;order=1
    else:
        if older is None:raise ValueError("BDF2 requires the older history")
        z=_array(older,"older history")
        if z.shape!=v.shape:raise ValueError("time history shape differs")
        ratio=h/previous_h
        if not np.isfinite(ratio) or ratio>2*(1+8*np.finfo(float).eps):
            raise ValueError("BDF2 step ratio exceeds 2")
        effective=h*(1+ratio)/(1+2*ratio)
        weight=ratio*ratio/(1+2*ratio)
        reference=v+weight*(v-z);order=2
    rate=(u-reference)/effective
    if not np.isfinite(rate).all():raise ValueError("nonfinite BDF rate")
    return rate,order


def pressure_rows(current,cells,velocity,pressure,velocity_rate,mesh_velocity,
                  *,density,tau,convection=True):
    """Assemble uncondensed fluid pressure test rows and their split terms.

    On an affine tetrahedron, all strong momentum terms are P1 or constant,
    so cell means are exact; no quadrature or solver call is necessary.
    tau is the explicitly supplied spatially constant coefficient per cell
    (a scalar broadcasts). The caller must supply valid, audited topology.
    """
    x=_array(current,"current coordinates")
    u,p=_array(velocity,"velocity"),_array(pressure,"pressure")
    ud,w=_array(velocity_rate,"velocity rate"),_array(mesh_velocity,"mesh velocity")
    t=np.asarray(cells);rho=_positive(density,"density")
    if type(convection) is not bool:raise ValueError("invalid convection flag")
    if (x.ndim!=2 or x.shape[1:]!=(3,) or not len(x)
            or u.shape!=x.shape or ud.shape!=x.shape or w.shape!=x.shape
            or p.shape!=(len(x),)):
        raise ValueError("invalid pressure-row nodal shapes")
    if (t.ndim!=2 or t.shape[1:]!=(4,) or not len(t) or t.dtype.kind not in "iu"
            or np.any(t<0) or np.any(t>=len(x)) or len(np.unique(t))!=len(x)):
        raise ValueError("invalid fluid Tet4 connectivity")
    coef=_array(tau,"fixed tau")
    if coef.shape==():coef=np.full(len(t),float(coef))
    if coef.shape!=(len(t),) or np.any(coef<0):raise ValueError("invalid fixed tau")
    edges=x[t[:,1:]]-x[t[:,:1]]
    volume=np.linalg.det(edges)/6
    if not np.isfinite(volume).all() or np.any(volume<=0):
        raise ValueError("nonpositive current Tet4 volume")
    grad=np.linalg.inv(edges).transpose(0,2,1)
    grad=np.concatenate((-grad.sum(axis=1,keepdims=True),grad),axis=1)
    gu=np.einsum("eai,eaj->eij",u[t],grad)
    gp=np.einsum("ea,eaj->ej",p[t],grad)
    div=np.trace(gu,axis1=1,axis2=2)
    inertial=rho*ud[t].mean(axis=1)
    advective=(rho*np.einsum("eij,ej->ei",gu,(u[t]-w[t]).mean(axis=1))
               if convection else np.zeros_like(inertial))

    def assemble(local):
        out=np.zeros(len(x))
        np.add.at(out,t.ravel(),local.ravel())
        return out

    galerkin=assemble(np.repeat((volume*div/4)[:,None],4,axis=1))
    def stabilization(momentum):
        return assemble((volume*coef)[:,None]*np.einsum("eaj,ej->ea",grad,momentum))
    inertia=stabilization(inertial)
    advection=stabilization(advective)
    pressure_term=stabilization(gp)
    pspg=inertia+advection+pressure_term
    result=dict(galerkin=galerkin,pspg_inertia=inertia,pspg_advection=advection,
                pspg_pressure=pressure_term,pspg=pspg,residual=galerkin+pspg,
                cell_divergence=div,cell_volume=volume)
    if any(not np.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite stabilized pressure rows")
    return result
