"""Topology-local quadratic Hessian recovery and SPD interpolation metric.

Reference coordinates are SI metres. A scalar field is explicit, including
its component/units chosen by the caller. No mixing across domain interfaces.
The metric is an interpolation heuristic, not a posteriori PDE error bound.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import combinations
import numpy as np
import meshio

from .bundle import _hash,_read,_write_json
from .config import keys,number
from .partition import _load
from .prolong import _domain,_arrays

EDGES=np.array(list(combinations(range(4),2)))


def settings(cfg):
    keys(cfg,("min_size_m","max_size_m","interpolation_tolerance"),
         ("rings","min_neighbors","max_neighbors","max_condition","max_size_ratio"))
    lo=number(cfg["min_size_m"],"min_size_m")
    hi=number(cfg["max_size_m"],"max_size_m")
    tol=number(cfg["interpolation_tolerance"],"interpolation_tolerance")
    if lo>hi or hi/lo>1e6:raise ValueError("invalid metric size interval")
    rings=cfg.get("rings",5);minimum=cfg.get("min_neighbors",12);maximum=cfg.get("max_neighbors",128)
    if (type(rings) is not int or not 1<=rings<=12 or type(minimum) is not int
            or type(maximum) is not int or not 9<=minimum<=maximum<=1024):
        raise ValueError("invalid patch recovery bounds")
    cond=number(cfg.get("max_condition",1e6),"max_condition")
    ratio=number(cfg.get("max_size_ratio",10.),"max_size_ratio")
    if cond<1 or not 1<=ratio<=1000:raise ValueError("invalid recovery condition or size ratio")
    return {"min_size_m":lo,"max_size_m":hi,"interpolation_tolerance":tol,
            "rings":rings,"min_neighbors":minimum,"max_neighbors":maximum,
            "max_condition":cond,"max_size_ratio":ratio}


def recover(points,cells,values,cfg):
    """Weighted nine-coefficient quadratic patch fit with fail-closed rank test."""
    p=settings(cfg)
    xyz=np.asarray(points,float);t=np.asarray(cells);u=np.asarray(values,float)
    from .quality import analyze
    analyze(xyz,t,np.full(len(t),10))
    if u.shape!=(len(xyz),) or not np.isfinite(u).all():
        raise ValueError("recovery requires one finite scalar value per vertex")
    neighbors=[set() for _ in xyz]
    for a,b in np.unique(np.sort(t[:,EDGES].reshape(-1,2),axis=1),axis=0):
        neighbors[a].add(int(b));neighbors[b].add(int(a))
    H=np.empty((len(xyz),3,3));conditions=[];used=[];residuals=[]
    for i in range(len(xyz)):
        reached={i};front={i};fit=None
        for _ in range(p["rings"]):
            front=set().union(*(neighbors[j] for j in front))-reached
            reached.update(front)
            if len(reached)-1<p["min_neighbors"]:continue
            ids=np.array(sorted(reached-{i}),dtype=np.int64)
            distances=np.linalg.norm(xyz[ids]-xyz[i],axis=1)
            order=np.lexsort((ids,distances))[:p["max_neighbors"]]
            ids=ids[order];d=distances[order]
            scale=float(d.max())
            if scale<=0:raise ValueError("coincident patch nodes")
            x,y,z=((xyz[ids]-xyz[i])/scale).T
            design=np.column_stack((x,y,z,.5*x*x,.5*y*y,.5*z*z,x*y,x*z,y*z))
            w=1/np.sqrt(np.maximum(d/scale,.1))
            A=design*w[:,None];b=(u[ids]-u[i])*w
            coeff,_,rank,sing=np.linalg.lstsq(A,b,rcond=None)
            cond=float(sing[0]/sing[-1]) if sing[-1]>0 else np.inf
            if rank==9 and cond<=p["max_condition"]:
                fit=coeff;conditions.append(cond);used.append(len(ids))
                residuals.append(float(np.linalg.norm(A@coeff-b)))
                break
            if not front:break
        if fit is None:raise ValueError(f"rank-deficient quadratic patch at node {i+1}")
        a,b,c,d,e,f=fit[3:]/scale**2
        H[i]=[[a,d,e],[d,b,f],[e,f,c]]
    if not np.isfinite(H).all():raise ValueError("nonfinite recovered Hessian")
    return H,{"max_patch_condition":max(conditions),"min_patch_neighbors":min(used),
              "max_patch_neighbors":max(used),"max_weighted_fit_residual":max(residuals)}


def metric(H,cfg):
    p=settings(cfg);H=np.asarray(H,float)
    if H.ndim!=3 or H.shape[1:]!=(3,3) or not np.isfinite(H).all():
        raise ValueError("expected finite symmetric 3x3 Hessian per node")
    if not np.array_equal(H,H.transpose(0,2,1)):raise ValueError("nonsymmetric Hessian")
    eig,Q=np.linalg.eigh(H)
    lo=1/p["max_size_m"]**2;hi=1/p["min_size_m"]**2
    # One-dimensional midpoint interpolation bound |H| h^2 / 8.
    values=np.clip(np.abs(eig)/(8*p["interpolation_tolerance"]),lo,hi)
    values=np.maximum(values,values.max(axis=1)[:,None]/p["max_size_ratio"]**2)
    M=(Q*values[:,None,:])@Q.transpose(0,2,1)
    M=.5*(M+M.transpose(0,2,1))
    spectrum=np.linalg.eigvalsh(M)
    if np.any(spectrum<=0) or np.any(spectrum[:,-1]/spectrum[:,0]>p["max_size_ratio"]**2*(1+1e-10)):
        raise ValueError("invalid recovered SPD metric")
    return M


def edge_scores(points,cells,M):
    x=points[cells[:,EDGES[:,0]]];y=points[cells[:,EDGES[:,1]]]
    d=y-x
    B=.5*(M[cells[:,EDGES[:,0]]]+M[cells[:,EDGES[:,1]]])
    return np.einsum("nki,nkij,nkj->nk",d,B,d).max(axis=1)


def export(source,field,destination,config,*,domain="all",name="u",displacement=None):
    cfg=settings(config);source=Path(source);field=Path(field);dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    identity=_hash(source/"manifest.json");digest=_hash(field)
    data=_load(source)
    if domain=="all" and set(data[2])!={10}:
        raise ValueError("FSI requires explicit fluid or solid domain for Hessian recovery")
    p,t,ids,ci=_domain(data,domain)
    pf,_=_arrays(field,p,t,[name],[],displacement,1e-10)
    u=pf[name]
    if u.ndim==2 and u.shape[1]==1:u=u[:,0]
    H,fit=recover(p,t,u,cfg);M=metric(H,cfg)
    score=edge_scores(p,t,M)
    marks=np.flatnonzero(score>1.)
    marks=marks[np.lexsort((ci[marks],-score[marks]))]
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-hessian-") as tmp:
        stage=Path(tmp)/"metric";stage.mkdir()
        path=stage/"metric.vtu"
        meshio.write_points_cells(path,p,[("tetra",t)],
            point_data={"RecoveredHessian_per_m2":H.reshape(-1,9),"Metric_per_m2":M.reshape(-1,9)},
            cell_data={"MaxMetricEdgeSquared":[score]})
        m=_read(path)
        if (not np.array_equal(m.points,p) or not np.array_equal(m.get_cells_type("tetra"),t)
                or not np.array_equal(m.point_data["RecoveredHessian_per_m2"],H.reshape(-1,9))
                or not np.array_equal(m.point_data["Metric_per_m2"],M.reshape(-1,9))
                or not np.array_equal(m.get_cell_data("MaxMetricEdgeSquared","tetra"),score)):
            raise ValueError("recovered metric readback failed")
        if identity!=_hash(source/"manifest.json") or digest!=_hash(field):
            raise ValueError("source or field changed during recovery")
        eigen=np.linalg.eigvalsh(M)
        report={"format":1,"method":"topology-local-quadratic-recovery","domain":domain,
                "field":name,"source_manifest_sha256":identity,"field_sha256":digest,
                "metric_sha256":_hash(path),"settings":cfg,"fit":fit,
                "principal_size_m":[float(1/np.sqrt(eigen.max())),float(1/np.sqrt(eigen.min()))],
                "max_metric_edge_squared":float(score.max()),
                "marked_cell_ids":(ci[marks]+1).tolist(),
                "scope":"scalar reference interpolation metric; not certified PDE error or MMG remesh"}
        _write_json(stage/"metric.json",report)
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return report
