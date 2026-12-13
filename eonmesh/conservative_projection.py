"""Bounded reference P0/P1 conservative projection by Tet4 common refinement.

Compute convex tetrahedron intersections and integrate exact affine products
over tetrahedral subdivisions. Operates on one valid nonoverlapping material
domain at a time. Both meshes must cover the same reference volume. This is
a floating-point serial reference method, not an ALE momentum/energy remap.
"""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from .bundle import _hash,_write_json,_read
from .config import keys,number
from .quality import analyze
from .partition import _load
from .prolong import _arrays,_domain,_integral

TRIPLES=np.array(list(combinations(range(8),3)),dtype=np.int64)


def settings(cfg):
    keys(cfg,(),("degree","geometry_tolerance","coverage_tolerance","integral_tolerance",
                 "max_pair_checks","max_intersections","coordinate_tolerance_m"))
    degree=cfg.get("degree",1);pairs=cfg.get("max_pair_checks",2000000);n=cfg.get("max_intersections",100000)
    if type(degree) is not int or degree not in (0,1) or type(pairs) is not int or not 1<=pairs<=20000000 or type(n) is not int or not 1<=n<=1000000:
        raise ValueError("invalid reference projection degree/work bounds")
    eps=number(cfg.get("geometry_tolerance",1e-11),"geometry_tolerance")
    cov=number(cfg.get("coverage_tolerance",1e-8),"coverage_tolerance")
    cons=number(cfg.get("integral_tolerance",1e-8),"integral_tolerance")
    if not 1e-14<=eps<=1e-7 or not eps<=cov<=1e-5 or not eps<=cons<=1e-5:
        raise ValueError("invalid dimensionless projection tolerances")
    return {"degree":degree,"geometry_tolerance":eps,"coverage_tolerance":cov,
            "integral_tolerance":cons,"max_pair_checks":pairs,"max_intersections":n,
            "coordinate_tolerance_m":number(cfg.get("coordinate_tolerance_m",1e-10),"coordinate_tolerance_m")}


def _basis(tet):
    """Columns are affine barycentric functions in normalized coordinates."""
    mat=np.column_stack((np.ones(4),tet))
    return np.linalg.inv(mat)


def _planes(basis):
    g=basis[1:].T
    norm=np.linalg.norm(g,axis=1)
    # inside: gradient dot x >= -constant
    return g/norm[:,None],-basis[0]/norm


def _bary(points,basis):
    return np.column_stack((np.ones(len(points)),points))@basis


def _intersection(a,b,ab,bb,tol):
    """Return convex intersection as center-to-triangulated-hull tetrahedra.

    All original vertices and all independent triples of supporting planes
    are checked against the full eight half-spaces. Tolerance is relative
    to a common domain length; small unresolved overlaps fail coverage.
    """
    from scipy.spatial import ConvexHull,QhullError
    A,da=_planes(ab);B,db=_planes(bb)
    planes=np.vstack((A,B));rhs=np.r_[da,db]
    mats=planes[TRIPLES];ds=rhs[TRIPLES]
    ok=np.abs(np.linalg.det(mats))>64*np.finfo(float).eps
    solved=np.linalg.solve(mats[ok],ds[ok,:,None])[:,:,0] if np.any(ok) else np.empty((0,3))
    candidates=np.vstack((a,b,solved))
    candidates=candidates[np.all(candidates@planes.T>=rhs-tol,axis=1)]
    vertices=[]
    for q in candidates:
        if not vertices or np.min(np.max(np.abs(np.asarray(vertices)-q),axis=1))>tol:
            vertices.append(q)
    if len(vertices)<4:return np.empty((0,4,3)),np.empty(0)
    points=np.asarray(vertices);center=points.mean(axis=0)
    if np.linalg.matrix_rank(points-center,tol=tol)<3:return np.empty((0,4,3)),np.empty(0)
    try:hull=ConvexHull(points)
    except QhullError as exc:raise ValueError("unresolved tetrahedral overlap geometry") from exc
    tetra=np.concatenate((np.broadcast_to(center,(len(hull.simplices),1,3)),
                         points[hull.simplices]),axis=1)
    v=np.abs(np.linalg.det(tetra[:,1:]-tetra[:,:1]))/6
    if not np.isfinite(v).all() or not np.isclose(v.sum(),hull.volume,rtol=1e-10,atol=tol**3):
        raise ValueError("intersection hull subdivision volume differs")
    good=v>0.
    return tetra[good],v[good]


def _validate(points,cells):
    p=np.asarray(points,dtype=float);t=np.asarray(cells)
    if (p.ndim!=2 or p.shape[1:]!=(3,) or not np.isfinite(p).all() or t.ndim!=2
        or t.shape[1:]!=(4,) or t.dtype.kind not in "iu" or not len(t)):
        raise ValueError("expected finite conforming Tet4 mesh")
    result=analyze(p,t,np.full(len(t),10,dtype=np.int64))
    if len(np.unique(t))!=len(p):raise ValueError("orphan mesh nodes")
    return p,t.astype(np.int64),result.volumes


def _coverage(accum,expected,tolerance,which):
    rel=np.abs(accum-expected)/expected
    if not np.isfinite(rel).all() or np.any(rel>tolerance):
        i=int(np.argmax(rel))
        raise ValueError(f"{which} overlap coverage differs at cell {i+1}: {rel[i]:.6g}")
    return float(rel.max())


def project(source_points,source_cells,target_points,target_cells,values,config=None):
    """P0 overlap averaging or P1 consistent-mass L2 projection.

    Values are scalar or component arrays, at source cells (degree 0)
    or vertices (degree 1). Returns target values and independent
    componentwise integral and bidirectional cell coverage receipts.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    cfg=settings(config or {});degree=cfg["degree"];tol=cfg["geometry_tolerance"]
    p,t,sv=_validate(source_points,source_cells);q,u,tv=_validate(target_points,target_cells)
    val=np.asarray(values,dtype=float);scalar=val.ndim==1
    if scalar:val=val[:,None]
    if val.ndim!=2 or val.shape[0]!=(len(p) if degree else len(t)) or not val.shape[1] or not np.isfinite(val).all():
        raise ValueError("invalid source projection field")
    if len(t)*len(u)>cfg["max_pair_checks"]:
        raise ValueError("reference projection pair-check budget exceeded")
    origin=np.minimum(p.min(axis=0),q.min(axis=0))
    length=float(np.max(np.maximum(p.max(axis=0),q.max(axis=0))-origin))
    if not np.isfinite(length) or length<=0:raise ValueError("invalid projection length scale")
    a=((p-origin)/length)[t];b=((q-origin)/length)[u]
    factor=length**3
    if not np.isfinite(factor) or factor<=0:raise ValueError("invalid projection volume scale")
    sb=np.array([_basis(v) for v in a]);tb=np.array([_basis(v) for v in b])
    low=a.min(axis=1);high=a.max(axis=1)
    sx=np.zeros(len(t));tx=np.zeros(len(u))
    rhs=np.zeros((len(q) if degree else len(u),val.shape[1]))
    count=0;subcells=0
    for j,tet in enumerate(b):
        candidate=np.flatnonzero(np.all(high>=tet.min(axis=0)-tol,axis=1)&
                                  np.all(low<=tet.max(axis=0)+tol,axis=1))
        for i in candidate:
            pieces,vol=_intersection(a[i],tet,sb[i],tb[j],tol)
            if not len(vol):continue
            count+=1;subcells+=len(vol)
            if count>cfg["max_intersections"]:raise ValueError("reference projection intersection budget exceeded")
            vol=vol*factor
            v=vol.sum();sx[i]+=v;tx[j]+=v
            if degree==0:rhs[j]+=v*val[i];continue
            X=pieces.reshape(-1,3)
            phi=_bary(X,tb[j]).reshape(-1,4,4)
            src=(_bary(X,sb[i])@val[t[i]]).reshape(-1,4,val.shape[1])
            # For affine f,g over a tetrahedron, integral f*g =
            # V/20 * ((sum f)(sum g) + sum(f_a*g_a)).
            contribution=(np.einsum("ni,nj->nij",phi.sum(axis=1),src.sum(axis=1))
                          +np.einsum("nki,nkj->nij",phi,src))
            rhs[u[j]]+=np.einsum("n,nij->ij",vol/20,contribution)
    sc=_coverage(sx,sv,cfg["coverage_tolerance"],"source")
    tc=_coverage(tx,tv,cfg["coverage_tolerance"],"target")
    if degree==0:
        out=rhs/tv[:,None];linear_error=0.
    else:
        row=np.repeat(u,4,axis=1).ravel();col=np.tile(u,(1,4)).ravel()
        local=(np.ones((4,4))+np.eye(4))/20
        data=(tv[:,None,None]*local).ravel()
        M=coo_matrix((data,(row,col)),shape=(len(q),len(q))).tocsr()
        out=np.asarray(spsolve(M,rhs)).reshape(rhs.shape)
        residual=M@out-rhs
        linear_error=float(np.max(np.abs(residual))/max(np.max(np.abs(rhs)),np.finfo(float).tiny))
        if not np.isfinite(linear_error) or linear_error>1e-9:raise ValueError("consistent-mass projection solve failed")
    initial,scale=_integral(val,t,sv,bool(degree));final,_=_integral(out,u,tv,bool(degree))
    error=np.abs(final-initial)
    if not np.isfinite(out).all() or not np.isfinite(error).all() or np.any(error>cfg["integral_tolerance"]*np.maximum(scale,np.finfo(float).tiny)):
        raise ValueError("projected componentwise integral differs")
    receipt={"format":1,"degree":degree,"source_cells":len(t),"target_cells":len(u),
             "intersection_pairs":count,"intersection_subtetrahedra":subcells,
             "max_source_coverage_relative_error":sc,"max_target_coverage_relative_error":tc,
             "linear_relative_residual":linear_error,"integral_before":initial.tolist(),
             "integral_after":final.tolist(),"integral_absolute_error":error.tolist(),
             "source_min":val.min(axis=0).tolist(),"source_max":val.max(axis=0).tolist(),
             "target_min":out.min(axis=0).tolist(),"target_max":out.max(axis=0).tolist(),
             "settings":cfg,
             "scope":"reference componentwise P0/P1 L2 projection on same material volume; not ALE state restart"}
    return (out[:,0] if scalar else out),receipt


def export(source,target,field,destination,config,*,domain="all",name="u",displacement=None):
    """Project an exactly identified source VTU field to a reference target."""
    import meshio
    source=Path(source).resolve(strict=True);target=Path(target).resolve(strict=True)
    field=Path(field).resolve(strict=True);dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    if any(dest.resolve()==x or x in dest.resolve().parents or dest.resolve() in x.parents for x in (source,target)):
        raise ValueError("projection destination must be separate from inputs")
    cfg=settings(config);old=_load(source);new=_load(target)
    if old[-1] is not None or new[-1] is not None:raise ValueError("anatomical projection needs a separate subdomain contract")
    if set(old[2])!=set(new[2]) or domain not in ("all","fluid","solid") or (domain=="all" and len(set(old[2]))!=1):
        raise ValueError("project one matching material domain at a time")
    p,t,_,_=_domain(old,domain);q,u,_,_=_domain(new,domain)
    degree=cfg["degree"]
    hashes=[_hash(source/"manifest.json"),_hash(target/"manifest.json"),_hash(field)]
    pf,cf=_arrays(field,p,t,[name] if degree else [],[] if degree else [name],displacement,cfg["coordinate_tolerance_m"])
    values,receipt=project(p,t,q,u,pf[name] if degree else cf[name],cfg)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-project-") as tmp:
        stage=Path(tmp)/"out";stage.mkdir();out=stage/"projection.vtu"
        meshio.write_points_cells(out,q,[("tetra",u)],
            point_data={name:values} if degree else None,cell_data=None if degree else {name:[values]})
        reread=_read(out);got=reread.point_data[name] if degree else reread.get_cell_data(name,"tetra")
        if not np.array_equal(reread.points,q) or not np.array_equal(reread.get_cells_type("tetra"),u) or not np.array_equal(got,values):
            raise ValueError("projection VTU readback differs")
        receipt.update(source_manifest_sha256=hashes[0],target_manifest_sha256=hashes[1],
                       source_field_sha256=hashes[2],projection_sha256=_hash(out),domain=domain,field=name)
        if hashes!=[_hash(source/"manifest.json"),_hash(target/"manifest.json"),_hash(field)]:
            raise ValueError("projection inputs changed")
        _write_json(stage/"projection.json",receipt)
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return receipt
