"""Independent fixed-tau fluid momentum and conforming reduced-row audit.

Natural prescribed pressure loads momentum rows, never fixes nodal pressure.
Only fluid-only free momentum rows are complete; shared rows also require
solid and ALE contributions. This is not a native solver or restart writer.
"""
import numpy as np

from .stabilized_continuity import pressure_rows, _array, _positive

_OUTWARD = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])


def _boundary(cells, faces, tags):
    t, f, r = map(np.asarray, (cells, faces, tags))
    if (f.ndim != 2 or f.shape[1:] != (3,) or not len(f) or f.dtype.kind not in 'iu'
            or r.shape != (len(f),) or r.dtype.kind not in 'iu' or np.any(r <= 0)):
        raise ValueError('invalid tagged fluid boundary')
    outward = t[:, _OUTWARD].reshape(-1, 3)
    keys, first, counts = np.unique(np.sort(outward,axis=1), axis=0, return_index=True,return_counts=True)
    if np.any(counts > 2):raise ValueError('nonmanifold fluid boundary')
    lookup = {tuple(k):outward[i] for k,i,c in zip(keys,first,counts) if c==1}
    given = [tuple(sorted(row)) for row in f]
    if len(given)!=len(lookup) or set(given)!=set(lookup):
        raise ValueError('tagged faces do not match complete fluid boundary')
    return np.array([lookup[k] for k in given]),r


def conforming_rows(cells, faces, tags, solid_end_nodes, *, inlet_tag, pressure_tags,
                    interface_tag=3):
    """Pinned cap-constrained conforming elastic FSI layout (no RCR).

    All three inlet velocity components are fixed; all shared velocity
    components alias the solid velocity master unless that node lies on a
    fixed solid cap. Fluid-only non-inlet velocity rows remain independent.
    No pressure row is eliminated by a natural pressure tag.
    """
    t = np.asarray(cells)
    if (t.ndim!=2 or t.shape[1:]!=(4,) or not len(t) or t.dtype.kind not in 'iu'
            or t.min()<0 or not np.array_equal(np.unique(t),np.arange(int(t.max())+1))):
        raise ValueError('invalid contiguous fluid topology')
    f,r = _boundary(t,faces,tags)
    n = int(t.max())+1
    if (type(inlet_tag) is not int or type(interface_tag) is not int
            or inlet_tag==interface_tag or not isinstance(pressure_tags,(tuple,list))
            or not pressure_tags or any(type(k) is not int for k in pressure_tags)
            or len(set(pressure_tags))!=len(pressure_tags)
            or set(pressure_tags)&{inlet_tag,interface_tag}
            or set(r)!=set(pressure_tags)|{inlet_tag,interface_tag}):
        raise ValueError('unsupported fluid tag roles')
    interface = np.unique(f[r==interface_tag]); inlet = np.unique(f[r==inlet_tag])
    pressure_boundary=np.unique(f[np.isin(r,pressure_tags)])
    cap = np.asarray(solid_end_nodes)
    if (cap.ndim!=1 or cap.dtype.kind not in 'iu' or len(np.unique(cap))!=len(cap)
            or not np.all(np.isin(cap,interface))):
        raise ValueError('invalid fixed shared solid cap nodes')
    # Both inlet and outlet mesh caps are fixed in this configuration.
    # A fluid mesh/velocity constraint may not alias a free solid master.
    if not np.array_equal(np.intersect1d(np.union1d(inlet,pressure_boundary),interface),np.sort(cap)):
        raise ValueError('cap constraints conflict with shared solid master')
    fixed=np.union1d(inlet,cap)
    shared=np.setdiff1d(interface,cap)
    pure=np.setdiff1d(np.arange(n),np.union1d(interface,inlet))
    if len(fixed)+len(shared)+len(pure)!=n:raise ValueError('incomplete fluid row partition')
    return dict(pressure=np.arange(n),pressure_boundary=pressure_boundary,
                fixed_velocity=fixed,shared_master=shared,pure_free_velocity=pure,
                interface=interface)


def momentum_rows(current,cells,velocity,pressure,velocity_rate,mesh_velocity,
                  faces,tags,loads,*,density,viscosity,tau):
    """Independent P1 Galerkin/SUPG momentum with natural traction.

    Affine Tet4, convection on, constant per-cell tau, zero grad-div and
    backflow. Explicit accepted velocity rate already includes time history.
    All terms are physical fluid rows before aliasing into structural masters.
    """
    # Validate the common nodal fields/geometry through the residual contract.
    p_rows=pressure_rows(current,cells,velocity,pressure,velocity_rate,mesh_velocity,
                         density=density,tau=tau)
    x,u,p,ud,w=(_array(a,k) for a,k in zip((current,velocity,pressure,velocity_rate,mesh_velocity),
        ('coordinates','velocity','pressure','rate','mesh velocity')))
    t=np.asarray(cells);V=p_rows['cell_volume'];rho=_positive(density,'density');mu=_positive(viscosity,'viscosity')
    coef=np.broadcast_to(_array(tau,'tau'),(len(t),))
    f,r=_boundary(t,faces,tags)
    if not isinstance(loads,dict) or any(type(k) is not int or k not in set(r) for k in loads):
        raise ValueError('invalid natural pressure tags')
    load={k:float(_array(v,'traction pressure')) for k,v in loads.items() if np.asarray(v).shape==()}
    if len(load)!=len(loads):raise ValueError('invalid scalar natural pressure')
    g=np.linalg.inv(x[t[:,1:]]-x[t[:,:1]]).transpose(0,2,1)
    g=np.concatenate((-g.sum(axis=1,keepdims=True),g),axis=1)
    gu=np.einsum('eai,eaj->eij',u[t],g)
    gp=np.einsum('ea,eaj->ej',p[t],g)
    transport=rho*(u[t]-w[t])
    m=rho*ud[t]+np.einsum('eij,eaj->eai',gu,transport)
    tested=(m+m.sum(axis=1,keepdims=True))/20
    viscous=mu*np.einsum('eij,eaj->eai',gu+gu.transpose(0,2,1),g)
    pressure_term=-p[t].mean(axis=1)[:,None,None]*g
    strong=tested+gp[:,None,:]/4
    flux=np.einsum('eai,eaj->eij',strong,transport)
    supg=coef[:,None,None]*np.einsum('eij,eaj->eai',flux,g)
    def assemble(local):
        out=np.zeros_like(x);np.add.at(out,t.ravel(),(V[:,None,None]*local).reshape(-1,3));return out
    terms=dict(viscous=assemble(viscous),inertia_advection=assemble(tested),
               pressure=assemble(pressure_term),supg=assemble(supg))
    traction=np.zeros_like(x)
    for k,v in load.items():
        q=f[r==k];a,b,c=x[q].transpose(1,0,2)
        force=v*np.cross(b-a,c-a)/6
        np.add.at(traction,q.ravel(),np.repeat(force,3,axis=0))
    terms['traction']=traction
    terms['momentum']=sum(terms.values());terms['pressure_rows']=p_rows['residual']
    if any(not np.isfinite(z).all() for z in terms.values()):raise ValueError('nonfinite fluid momentum audit')
    return terms


def constant_pressure_action(current,cells):
    """Exact derivative of physical momentum rows under p -> p + constant."""
    x,t=np.asarray(current,dtype=float),np.asarray(cells)
    edges=x[t[:,1:]]-x[t[:,:1]];V=np.linalg.det(edges)/6
    if not np.isfinite(V).all() or np.any(V<=0):raise ValueError('invalid pressure action geometry')
    g=np.linalg.inv(edges).transpose(0,2,1);g=np.concatenate((-g.sum(1,keepdims=True),g),axis=1)
    out=np.zeros_like(x);np.add.at(out,t.ravel(),(-V[:,None,None]*g).reshape(-1,3))
    return out


def gauge_diagnostic(momentum, action, pure_free):
    """Best constant shift on pure-fluid free rows only; diagnostic, not solve."""
    a=np.asarray(action)[pure_free].ravel();r=np.asarray(momentum)[pure_free].ravel()
    denom=float(a@a)
    if not np.isfinite(denom) or denom<=0:raise ValueError('constant mode invisible on pure fluid free rows')
    shift=-float(a@r)/denom
    best=r+shift*a
    return dict(pure_free_constant_action_l2=float(np.linalg.norm(a)),
                constant_shift=shift,pure_free_residual_before_l2=float(np.linalg.norm(r)),
                pure_free_residual_best_l2=float(np.linalg.norm(best)),
                pure_free_residual_before_max=float(np.max(np.abs(r))),
                pure_free_residual_best_max=float(np.max(np.abs(best))))


def conforming_alias(n, fluid_ids, solid_ids, rows, solid_fixed, fluid_mesh_fixed):
    """Physical flat slot -> independent representative, or -1 if fixed.

    For the supported conforming cap configuration, both fluid velocity
    and mesh displacement at a free interface node alias structural velocity.
    A mesh trace displacement is lifted by the solver, not equal to velocity.
    """
    fi,si,sf,mf=map(np.asarray,(fluid_ids,solid_ids,solid_fixed,fluid_mesh_fixed))
    if type(n) is not int or n<=0 or any(a.ndim!=1 or a.dtype.kind not in 'iu' or
            len(np.unique(a))!=len(a) or np.any(a<0) or np.any(a>=n) for a in (fi,si,sf,mf)):
        raise ValueError('invalid global node layout')
    if (not np.array_equal(np.union1d(fi,si),np.arange(n)) or not np.all(np.isin(sf,si))
            or not np.all(np.isin(mf,fi)) or not np.array_equal(fi[rows['interface']],np.intersect1d(fi,si))
            or not np.array_equal(np.intersect1d(sf,fi),np.intersect1d(fi[rows['fixed_velocity']],si))):
        raise ValueError('inconsistent conforming slot layout')
    a=np.full((n,10),-1,dtype=np.int64);slots=np.arange(10*n).reshape(n,10)
    a[fi,3]=slots[fi,3];free=np.setdiff1d(si,sf);a[free,7:10]=slots[free,7:10]
    free=fi[rows['pure_free_velocity']];a[free,:3]=slots[free,:3]
    free=np.setdiff1d(np.setdiff1d(fi,si),mf);a[free,4:7]=slots[free,4:7]
    shared=fi[rows['shared_master']];a[shared,:3]=a[shared,7:10];a[shared,4:7]=a[shared,7:10]
    return a
