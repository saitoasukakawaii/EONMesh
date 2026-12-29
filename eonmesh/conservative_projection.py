"""Bounded reference P0/P1 conservative projection by Tet4 common refinement.

Compute convex tetrahedron intersections and integrate exact affine products
over tetrahedral subdivisions. Operates on one valid nonoverlapping material
domain at a time. Both meshes must cover the same reference volume. This is
a floating-point serial reference method, not an ALE momentum/energy remap.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import _hash, _read, _write_json
from .channel_transfer import projection_channels, projection_parts
from .config import keys, number
from .conservative_remap import build_map, intersection_subtetrahedra
from .partition import _load
from .prolong import _arrays, _domain, _integral
from .quality import analyze


def settings(cfg):
    keys(cfg,(),("degree","coverage_tolerance","integral_tolerance",
                 "max_pair_checks","max_intersections","coordinate_tolerance_m"))
    degree=cfg.get("degree",1);pairs=cfg.get("max_pair_checks",2000000);n=cfg.get("max_intersections",100000)
    if type(degree) is not int or degree not in (0,1) or type(pairs) is not int or not 1<=pairs<=20000000 or type(n) is not int or not 1<=n<=1000000:
        raise ValueError("invalid reference projection degree/work bounds")
    cov=number(cfg.get("coverage_tolerance",2e-9),"coverage_tolerance")
    cons=number(cfg.get("integral_tolerance",1e-8),"integral_tolerance")
    if not 0<cov<=1e-8 or not 0<cons<=1e-8:
        raise ValueError("invalid dimensionless projection tolerances")
    return {"degree":degree,"coverage_tolerance":cov,
            "integral_tolerance":cons,"max_pair_checks":pairs,"max_intersections":n,
            "coordinate_tolerance_m":number(cfg.get("coordinate_tolerance_m",1e-10),"coordinate_tolerance_m")}


def _basis(tet):
    """Columns are affine barycentric functions in normalized coordinates."""
    mat=np.column_stack((np.ones(4),tet))
    return np.linalg.inv(mat)


def _bary(points,basis):
    return np.column_stack((np.ones(len(points)),points))@basis


def _validate(points,cells):
    p=np.asarray(points,dtype=float);t=np.asarray(cells)
    if (p.ndim!=2 or p.shape[1:]!=(3,) or not np.isfinite(p).all() or t.ndim!=2
        or t.shape[1:]!=(4,) or t.dtype.kind not in "iu" or not len(t)):
        raise ValueError("expected finite conforming Tet4 mesh")
    result=analyze(p,t,np.full(len(t),10,dtype=np.int64))
    if len(np.unique(t))!=len(p):raise ValueError("orphan mesh nodes")
    return p,t.astype(np.int64),result.volumes


def project(source_points,source_cells,target_points,target_cells,values,config=None,*,channels=None):
    """P0 overlap averaging or P1 consistent-mass L2 projection.

    Values are scalar or component arrays, at source cells (degree 0)
    or vertices (degree 1). Returns target values and independent
    componentwise integral and bidirectional cell coverage receipts.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    cfg=settings(config or {});degree=cfg["degree"]
    p,t,sv=_validate(source_points,source_cells);q,u,tv=_validate(target_points,target_cells)
    val=np.asarray(values,dtype=float);scalar=val.ndim==1
    if scalar:val=val[:,None]
    if val.ndim!=2 or val.shape[0]!=(len(p) if degree else len(t)) or not val.shape[1] or not np.isfinite(val).all():
        raise ValueError("invalid source projection field")
    # Reuse MOPT-33's existing deterministic BVH, overlap coverage,
    # material barrier and P0 transfer; do not duplicate geometry search.
    left,right,parts=projection_parts(t,u,channels,degree)
    overlap=build_map(p,t,left,q,u,right,
                      tolerance=cfg["coverage_tolerance"],max_pairs=cfg["max_pair_checks"])
    if len(overlap.volumes)>cfg["max_intersections"]:
        raise ValueError("reference projection intersection budget exceeded")
    coverage=overlap.validate()
    sc=coverage["source_max_relative_coverage_error"];tc=coverage["target_max_relative_coverage_error"]
    count=len(overlap.volumes);subcells=0
    if degree==0:
        out,_=overlap.apply(val);linear_error=0.
    else:
        rhs=np.zeros((len(q),val.shape[1]))
        for i,j,measure in zip(overlap.source,overlap.target,overlap.volumes):
            pieces,vol,origin,length=intersection_subtetrahedra(p[t[i]],q[u[j]])
            if not len(vol) or not np.isclose(vol.sum(),measure,rtol=2e-10,atol=0):
                raise ValueError("common refinement piece volume differs from overlap map")
            subcells+=len(vol)
            sb=_basis((p[t[i]]-origin)/length)
            tb=_basis((q[u[j]]-origin)/length)
            X=pieces.reshape(-1,3)
            phi=_bary(X,tb).reshape(-1,4,4)
            src=(_bary(X,sb)@val[t[i]]).reshape(-1,4,val.shape[1])
            contribution=(np.einsum("ni,nj->nij",phi.sum(axis=1),src.sum(axis=1))
                          +np.einsum("nki,nkj->nij",phi,src))
            rhs[u[j]]+=np.einsum("n,nij->ij",vol/20,contribution)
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
             "intersection_pairs":count,"candidate_pairs":coverage["candidate_pairs"],"intersection_subtetrahedra":subcells,
             "max_source_coverage_relative_error":sc,"max_target_coverage_relative_error":tc,
             "linear_relative_residual":linear_error,"integral_before":initial.tolist(),
             "integral_after":final.tolist(),"integral_absolute_error":error.tolist(),
             "source_min":val.min(axis=0).tolist(),"source_max":val.max(axis=0).tolist(),
             "target_min":out.min(axis=0).tolist(),"target_max":out.max(axis=0).tolist(),
             "settings":cfg,
             "scope":"reference componentwise P0/P1 L2 projection on same material volume; not ALE state restart"}
    if channels is not None:
        receipt["channels"] = {}
        for k, sm, tm, _, rows in parts:
            before, magnitude = _integral(val if degree else val[sm], t[sm], sv[sm], bool(degree))
            after, _ = _integral(out if degree else out[tm], u[tm], tv[tm], bool(degree))
            relative = abs(after-before) / np.maximum(magnitude, np.finfo(float).tiny)
            if not np.isfinite(relative).all() or (relative > cfg["integral_tolerance"]).any():
                raise ValueError(f"projected channel {k} integral differs")
            if degree:
                local_scale = np.maximum(np.abs(rhs[rows]).max(axis=0), np.finfo(float).tiny)
                local_error = np.abs(residual[rows]).max(axis=0) / local_scale
                if not np.isfinite(local_error).all() or (local_error > 1e-9).any():
                    raise ValueError(f"channel {k} projection residual exceeds tolerance")
            receipt["channels"][k] = dict(
                source_cells=int(sm.sum()), target_cells=int(tm.sum()),
                integral_before=before.tolist(), integral_after=after.tolist(),
                integral_relative_error=relative.tolist(),
            )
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
    groups=projection_channels(source,target,old,new,domain)
    values,receipt=project(p,t,q,u,pf[name] if degree else cf[name],cfg,channels=groups)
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
