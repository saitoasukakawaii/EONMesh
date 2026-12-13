"""Explicit constant-coefficient scalar P1 Poisson residual indicator.

All physical boundary faces are Dirichlet; no Neumann residual, moving
geometry, mixed elasticity, Navier-Stokes, or clinical error claim.
"""
from pathlib import Path
import numpy as np

from .quality import analyze, _tet_face_order, _face_vertices
from .bundle import _read, _hash
from .partition import _load
from .config import number


def indicator(points,cells,values,rhs,diffusivity=1.):
    rhs=number(rhs,"rhs",positive=False)
    k=number(diffusivity,"diffusivity")
    values=np.asarray(values,dtype=float)
    if values.shape!=(len(points),) or not np.isfinite(values).all():
        raise ValueError("one finite scalar P1 value per source node is required")
    a=analyze(points,cells,np.full(len(cells),10))
    xyz=points[cells];u=values[cells]
    jac=xyz[:,1:]-xyz[:,:1]
    grad=np.linalg.solve(jac,(u[:,1:]-u[:,:1])[:,:,None])[:,:,0]
    edges=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    h=np.linalg.norm(xyz[:,edges[:,0]]-xyz[:,edges[:,1]],axis=2).max(axis=1)
    # -div(k grad u_h)=0 inside each affine element; residual is f.
    eta=(h*rhs)**2*a.volumes/k
    order,pair=_tet_face_order(cells)
    left,right=order[:-1][pair],order[1:][pair]
    f=_face_vertices(cells,left)
    p,q,r=points[f].transpose(1,0,2)
    normal=np.cross(q-p,r-p);norm=np.linalg.norm(normal,axis=1)
    hf=np.maximum.reduce((np.linalg.norm(q-p,axis=1),np.linalg.norm(r-p,axis=1),
                          np.linalg.norm(r-q,axis=1)))
    jump=k*np.einsum("ij,ij->i",grad[left//4]-grad[right//4],normal/norm[:,None])
    # One half of each interior-face contribution is assigned to each cell.
    contribution=.5*hf*(norm*.5)*jump**2/k
    np.add.at(eta,left//4,contribution);np.add.at(eta,right//4,contribution)
    if not np.isfinite(eta).all() or np.any(eta<0):
        raise ValueError("invalid residual indicator")
    return eta


def mark(eta,theta=.5):
    theta=number(theta,"theta")
    if theta>1:raise ValueError("theta must be in (0,1]")
    eta=np.asarray(eta,float)
    if eta.ndim!=1 or not len(eta) or not np.isfinite(eta).all() or np.any(eta<0):
        raise ValueError("invalid squared residual indicators")
    total=float(eta.sum())
    if total==0:return np.array([],dtype=np.int64)
    ids=np.lexsort((np.arange(len(eta)),-eta))
    n=min(len(ids),int(np.searchsorted(np.cumsum(eta[ids]),theta*total,side="left"))+1)
    return ids[:n]


def estimate(source,field,*,name="u",rhs=0.,diffusivity=1.,theta=.5):
    p,t,r,a,tags,anatomy=_load(source)
    if set(r)!={10} or anatomy is not None:
        raise ValueError("P1 Poisson indicator currently requires one fluid-tag Tet4 domain")
    field=Path(field);digest=_hash(field)
    mesh=_read(field)
    if name not in mesh.point_data:
        raise ValueError("scalar field not found")
    value=np.asarray(mesh.point_data[name])
    if len(mesh.points)!=len(p) or value.shape not in ((len(p),),(len(p),1)):
        raise ValueError("field must cover every original mesh point exactly")
    lookup={tuple(x):i for i,x in enumerate(mesh.points)}
    if len(lookup)!=len(p):raise ValueError("duplicate field points")
    try:u=value.ravel()[[lookup[tuple(x)] for x in p]]
    except KeyError as exc:raise ValueError("field coordinates do not match source mesh") from exc
    eta=indicator(p,t,u,rhs,diffusivity)
    ids=mark(eta,theta)
    if _hash(field)!=digest:raise ValueError("field changed during estimation")
    return {"format":1,"estimator":"constant-k-P1-Poisson-all-Dirichlet",
            "source_manifest_sha256":_hash(Path(source)/"manifest.json"),
            "field_sha256":digest,"field":name,"rhs":float(rhs),"diffusivity":float(diffusivity),
            "theta":float(theta),"eta_l2":float(np.sqrt(eta.sum())),
            "eta_squared":eta.tolist(),"marked_cell_ids":(ids+1).tolist()}

def stokes_indicator(points,cells,velocity,pressure,viscosity=1.,force=(0.,0.,0.)):
    """Exploratory steady constant-viscosity P1/P1 Stokes indicator.

    Momentum cell residual, incompressibility residual and interior stress
    jumps. Equal-order stabilization and traction/FSI residuals are not
    included; this is not a certified estimator of the stabilized solution.
    """
    mu=number(viscosity,"viscosity")
    v=np.asarray(velocity,float);p=np.asarray(pressure,float).ravel();f=np.asarray(force,float)
    if (v.shape!=(len(points),3) or p.shape!=(len(points),) or f.shape!=(3,)
            or not np.isfinite(v).all() or not np.isfinite(p).all() or not np.isfinite(f).all()):
        raise ValueError("finite P1 velocity, pressure and constant 3D force required")
    a=analyze(points,cells,np.full(len(cells),10))
    x=points[cells];u=v[cells];pr=p[cells]
    jac=x[:,1:]-x[:,:1]
    # G has derivative index first and velocity component second.
    g=np.linalg.solve(jac,u[:,1:]-u[:,:1])
    dp=np.linalg.solve(jac,(pr[:,1:]-pr[:,:1])[:,:,None])[:,:,0]
    edges=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    h=np.linalg.norm(x[:,edges[:,0]]-x[:,edges[:,1]],axis=2).max(axis=1)
    eta=a.volumes*(h*h/mu*np.sum((f-dp)**2,axis=1)+mu*np.trace(g,axis1=1,axis2=2)**2)
    order,pair=_tet_face_order(cells)
    left,right=order[:-1][pair],order[1:][pair]
    faces=_face_vertices(cells,left)
    x,y,z=points[faces].transpose(1,0,2)
    normal=np.cross(y-x,z-x);norm=np.linalg.norm(normal,axis=1)
    hf=np.maximum.reduce((np.linalg.norm(y-x,axis=1),np.linalg.norm(z-x,axis=1),
                          np.linalg.norm(z-y,axis=1)))
    stress=mu*(g+g.transpose(0,2,1))
    # A conforming P1 pressure has exactly the same trace on both sides.
    jump=np.einsum("nij,nj->ni",stress[left//4]-stress[right//4],normal/norm[:,None])
    contribution=.5*hf*(norm*.5)*np.sum(jump**2,axis=1)/mu
    np.add.at(eta,left//4,contribution);np.add.at(eta,right//4,contribution)
    if not np.isfinite(eta).all() or np.any(eta<0):
        raise ValueError("invalid Stokes residual indicator")
    return eta


def estimate_stokes(source,field,*,viscosity=1.,force=(0.,0.,0.),theta=.5):
    source=Path(source);identity=_hash(source/"manifest.json")
    p,t,r,a,tags,anatomy=_load(source)
    if set(r)!={10} or anatomy is not None:
        raise ValueError("Stokes indicator requires a single fluid-tag Tet4 domain")
    field=Path(field);digest=_hash(field);mesh=_read(field)
    if len(mesh.points)!=len(p) or not {"velocity","pressure"}<=mesh.point_data.keys():
        raise ValueError("Stokes field must cover the complete source mesh")
    lookup={tuple(x):i for i,x in enumerate(mesh.points)}
    if len(lookup)!=len(p):raise ValueError("duplicate field coordinates")
    try:ids=[lookup[tuple(x)] for x in p]
    except KeyError as exc:raise ValueError("field coordinates do not match source mesh") from exc
    eta=stokes_indicator(p,t,mesh.point_data["velocity"][ids],mesh.point_data["pressure"][ids],
                         viscosity,force)
    marked=mark(eta,theta)
    if _hash(field)!=digest or _hash(source/"manifest.json")!=identity:
        raise ValueError("source or solution changed during estimation")
    return {"format":1,"estimator":"steady-P1P1-Stokes-all-Dirichlet-exploratory",
            "source_manifest_sha256":identity,"field_sha256":digest,"viscosity":float(viscosity),
            "force":[float(v) for v in force],"theta":float(theta),"eta_l2":float(np.sqrt(eta.sum())),
            "eta_squared":eta.tolist(),"marked_cell_ids":(marked+1).tolist()}
