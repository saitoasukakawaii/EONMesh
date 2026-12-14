"""Analytic fluid momentum/pressure actions for the pinned affine ALE kernel.

Fixed density, viscosity, cellwise tau and natural pressure loads; convection
on, zero grad-div/backflow, no RCR. Independent physical directions, not
condensed FSI rows or a complete nonlinear Jacobian.
"""
import numpy as np

from .reduced_pressure_audit import momentum_rows, _boundary
from .stabilized_continuity import _array, _positive

_KEYS = ('current', 'velocity', 'pressure', 'velocity_rate', 'mesh_velocity')
_TERMS = ('viscous', 'inertia_advection', 'pressure', 'supg')


def _prepare(current, cells, velocity, pressure, velocity_rate, mesh_velocity,
             faces, tags, loads, *, density, viscosity, tau):
    # Apply the same geometry, field, boundary and coefficient contract.
    momentum_rows(current, cells, velocity, pressure, velocity_rate, mesh_velocity,
                  faces, tags, loads, density=density, viscosity=viscosity, tau=tau)
    fields = tuple(_array(v, k) for k, v in zip(_KEYS,
                   (current, velocity, pressure, velocity_rate, mesh_velocity)))
    t = np.asarray(cells)
    f, r = _boundary(t, faces, tags)
    rho = _positive(density, 'density')
    mu = _positive(viscosity, 'viscosity')
    coef = np.broadcast_to(_array(tau, 'tau'), (len(t),))
    return fields, t, f, r, rho, mu, coef


def _cell_data(fields, t, rho):
    x, u, p, ud, w = (a[t] for a in fields)
    E = x[:, 1:]-x[:, :1]
    V = np.linalg.det(E)/6
    g = np.linalg.inv(E).transpose(0, 2, 1)
    g = np.concatenate((-g.sum(axis=1, keepdims=True), g), axis=1)
    G = np.einsum('eai,eaj->eij', u, g)
    P = np.einsum('ea,eaj->ej', p, g)
    transport = rho*(u-w)
    m = rho*ud+np.einsum('eij,eaj->eai', G, transport)
    tested = (m+m.sum(axis=1, keepdims=True))/20
    strong = tested+P[:, None, :]/4
    flux = np.einsum('eai,eaj->eij', strong, transport)
    return V, g, u, p, G, P, transport, m, tested, strong, flux


def _local_action(data, directions, rho, mu, tau):
    V, g, u, p, G, P, c, m, tested, strong, flux = data
    dx, du, dp, dud, dw = directions
    H = np.einsum('eai,eaj->eij', dx, g)
    dV = V*np.trace(H, axis1=1, axis2=2)
    dg = -np.einsum('eai,eij->eaj', g, H)
    dG = np.einsum('eai,eaj->eij', du, g)+np.einsum('eai,eaj->eij', u, dg)
    dP = np.einsum('ea,eaj->ej', dp, g)+np.einsum('ea,eaj->ej', p, dg)
    dc = rho*(du-dw)
    dm = rho*dud+np.einsum('eij,eaj->eai', dG, c)+np.einsum('eij,eaj->eai', G, dc)
    dt = (dm+dm.sum(axis=1, keepdims=True))/20
    ds = dt+dP[:, None, :]/4
    dflux = np.einsum('eai,eaj->eij', ds, c)+np.einsum('eai,eaj->eij', strong, dc)
    stress = G+G.transpose(0, 2, 1)
    dstress = dG+dG.transpose(0, 2, 1)
    pm, dpm = p.mean(1)[:, None, None], dp.mean(1)[:, None, None]
    def act(A, dA):
        return V[:, None, None]*dA+dV[:, None, None]*A
    local = dict(
        viscous=act(mu*np.einsum('eij,eaj->eai', stress, g),
                    mu*(np.einsum('eij,eaj->eai', dstress, g)+np.einsum('eij,eaj->eai', stress, dg))),
        inertia_advection=act(tested, dt),
        pressure=act(-pm*g, -dpm*g-pm*dg),
        supg=act(tau[:, None, None]*np.einsum('eij,eaj->eai', flux, g),
                 tau[:, None, None]*(np.einsum('eij,eaj->eai', dflux, g)+np.einsum('eij,eaj->eai', flux, dg))))
    # Independent pressure-row action, also checked against MESH-58E.
    mean = m.mean(1)+P
    dmean = dm.mean(1)+dP
    val = np.trace(G, axis1=1, axis2=2)[:, None]/4+tau[:, None]*np.einsum('eaj,ej->ea', g, mean)
    dval = np.trace(dG, axis1=1, axis2=2)[:, None]/4+tau[:, None]*(
        np.einsum('eaj,ej->ea', dg, mean)+np.einsum('eaj,ej->ea', g, dmean))
    local['pressure_rows'] = V[:, None]*dval+dV[:, None]*val
    return local


def momentum_action(current, cells, velocity, pressure, velocity_rate, mesh_velocity,
                    faces, tags, loads, *, density, viscosity, tau,
                    d_current=None, d_velocity=None, d_pressure=None,
                    d_velocity_rate=None, d_mesh_velocity=None):
    """Return analytic split actions and both physical fluid test rows.

    Directions are independent; omitted directions are zero. Include the
    current volume, gradient and outward area-normal derivatives. The
    caller must supply any BE/BDF2 chain rule and subsequent slot mapping.
    """
    fields,t,f,r,rho,mu,coef = _prepare(current,cells,velocity,pressure,velocity_rate,
                                        mesh_velocity,faces,tags,loads,
                                        density=density,viscosity=viscosity,tau=tau)
    delta = []
    for k,a,d in zip(_KEYS,fields,(d_current,d_velocity,d_pressure,d_velocity_rate,d_mesh_velocity)):
        v = np.zeros_like(a) if d is None else _array(d, k+' direction')
        if v.shape != a.shape:raise ValueError('invalid '+k+' direction shape')
        delta.append(v)
    x = fields[0]; dx = delta[0]
    local = _local_action(_cell_data(fields,t,rho), tuple(v[t] for v in delta), rho,mu,coef)
    out = {}
    for k,a in local.items():
        v = np.zeros(len(x)) if k=='pressure_rows' else np.zeros_like(x)
        np.add.at(v,t.ravel(),a.reshape((-1,)+v.shape[1:]))
        out[k] = v
    traction = np.zeros_like(x)
    for k,v in loads.items():
        q=f[r==k];a,b,c=x[q].transpose(1,0,2);da,db,dc=dx[q].transpose(1,0,2)
        force=float(v)*(np.cross(db-da,c-a)+np.cross(b-a,dc-da))/6
        np.add.at(traction,q.ravel(),np.repeat(force,3,axis=0))
    out['traction']=traction
    out['momentum']=sum(out[k] for k in (*_TERMS,'traction'))
    if any(not np.isfinite(v).all() for v in out.values()):raise ValueError('nonfinite fluid tangent')
    return out


def frozen_geometry_blocks(current, cells, velocity, pressure, velocity_rate, mesh_velocity,
                           faces, tags, loads, *, density, viscosity, tau):
    """Assemble analytic CSR partials for both test spaces at fixed geometry.

    Returns blocks[field][test_space], field in velocity, pressure,
    velocity_rate, mesh_velocity. Momentum rows and vector columns are
    node-major. Local analytic seeding (no global finite differences),
    with bounded 2048-cell temporary blocks; no solve or condensation.
    """
    from scipy.sparse import coo_matrix, csr_matrix
    fields,t,_,_,rho,mu,coef = _prepare(current,cells,velocity,pressure,velocity_rate,
                                        mesh_velocity,faces,tags,loads,
                                        density=density,viscosity=viscosity,tau=tau)
    n=len(fields[0]); blocks={}
    for k,name in enumerate(_KEYS[1:],1):
        width=1 if name=='pressure' else 3
        blocks[name]={'momentum':csr_matrix((3*n,width*n)), 'pressure_rows':csr_matrix((n,width*n))}
    for start in range(0,len(t),2048):
        c=t[start:start+2048]; coef0=coef[start:start+len(c)]; E=len(c)
        data=_cell_data(fields,c,rho)
        seeds=[np.zeros_like(v[c]) for v in fields]
        mr=(3*c[:,:,None]+np.arange(3)).reshape(E,12)
        for k,name in enumerate(_KEYS[1:],1):
            width=1 if name=='pressure' else 3
            cols=(width*c[:,:,None]+np.arange(width)).reshape(E,4*width)
            Bm=np.empty((E,12,4*width)); Bp=np.empty((E,4,4*width))
            for j in range(4*width):
                seed=seeds[k].reshape(E,4*width)
                seed[:,j]=1.
                out=_local_action(data,seeds,rho,mu,coef0)
                seed[:,j]=0.
                Bm[:,:,j]=sum(out[a] for a in _TERMS).reshape(E,12)
                Bp[:,:,j]=out['pressure_rows']
            for key,rows,B in (('momentum',mr,Bm),('pressure_rows',c,Bp)):
                if not np.isfinite(B).all():raise ValueError('nonfinite local tangent block')
                rr=np.broadcast_to(rows[:,:,None],B.shape).ravel()
                cc=np.broadcast_to(cols[:,None,:],B.shape).ravel()
                blocks[name][key]+=coo_matrix((B.ravel(),(rr,cc)),shape=blocks[name][key].shape).tocsr()
    for pair in blocks.values():
        for B in pair.values():
            B.eliminate_zeros()
            if not np.isfinite(B.data).all():raise ValueError('nonfinite assembled tangent block')
    return blocks
