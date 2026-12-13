"""Verified nested Tet4 refinement transfer; exact P1/P0 reference integrals.

Only the accepted one-pass edge-bisection transform is supported. Fields
are supplied on the original reference mesh, or on a deformed VTU with a
specified displacement field. Domain traces remain distinct. No general
non-nested projection, conservative ALE remap, or solver checkpoint writer.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import meshio

from .bundle import _hash,_read,_write_json
from .config import keys,load_json,number
from .domains import split
from .partition import _load
from .refine import _children
from .transform import verify


def _canon(cell):
    return tuple(sorted(map(int,cell)))


def lineage(source,derived):
    """Reconstruct exact parent and midpoint relations from a checked receipt."""
    receipt=verify(source,derived)
    if receipt["method"]!="refine":
        raise ValueError("nested transfer requires edge refinement, not topology flips")
    old=_load(source);new=_load(Path(derived)/"mesh")
    p,t,r,a,tags,_=old;q,c,s,b,st,_=new
    edges={step["midpoint"]:tuple(step["edge"]) for step in receipt["operations"]}
    replacements={i:(tuple(step["edge"]),step["midpoint"]) for step in receipt["operations"] for i in step["cells"]}
    parents={}
    for i,row in enumerate(t):
        children=_children(t[i:i+1],*replacements[i]) if i in replacements else t[i:i+1]
        for cell in children:
            key=(int(r[i]),_canon(cell))
            if key in parents:raise ValueError("ambiguous nested cell parent")
            parents[key]=i
    ids=np.array([parents[(int(label),_canon(cell))] for cell,label in zip(c,s)],dtype=np.int64)
    if len(parents)!=len(c) or not np.allclose(np.bincount(ids,weights=b.volumes,minlength=len(t)),
                                              a.volumes,rtol=1e-12,atol=0):
        raise ValueError("nested parent volumes do not close")
    return old,new,edges,ids


def _domain(data,name):
    p,t,r,a,tags,_=data
    if name=="all":return p,t,np.arange(len(p)),np.arange(len(t))
    for d in split(p,t,r,a,tags):
        if d.name==name:
            return d.points,d.cells,d.global_ids,np.flatnonzero(r==d.region)
    raise ValueError("unknown source domain "+str(name))


def _arrays(path,points,cells,point_names,cell_names,displacement,tolerance):
    """Map an exact Tet4 field snapshot by recovered reference coordinates."""
    from scipy.spatial import cKDTree
    mesh=_read(path)
    t=mesh.get_cells_type("tetra")
    if len(t)!=len(cells) or not len(t):
        raise ValueError("snapshot Tet4 count differs from source domain")
    used=np.unique(t)
    coords=np.asarray(mesh.points[used],float)
    if displacement is not None:
        if displacement not in mesh.point_data:raise ValueError("missing coordinate displacement")
        d=np.asarray(mesh.point_data[displacement],float)
        if d.shape!=(len(mesh.points),3) or not np.isfinite(d[used]).all():
            raise ValueError("invalid coordinate displacement")
        coords=coords-d[used]
    if len(used)!=len(points) or not np.isfinite(coords).all():
        raise ValueError("snapshot nodes differ from source domain")
    tree=cKDTree(points)
    dist,match=tree.query(coords,p=np.inf)
    if (np.any(dist>tolerance) or len(np.unique(match))!=len(used)
            or np.any(tree.query(coords,k=2,p=np.inf)[0][:,1]<=tolerance)):
        raise ValueError("nonbijective or ambiguous reference coordinates")
    lookup=np.full(len(mesh.points),-1,dtype=np.int64);lookup[used]=match
    source_cells={_canon(row):i for i,row in enumerate(cells)}
    try:ci=np.array([source_cells[_canon(row)] for row in lookup[t]],dtype=np.int64)
    except KeyError as exc:raise ValueError("field connectivity differs from source") from exc
    if len(np.unique(ci))!=len(cells):
        raise ValueError("duplicate snapshot tetrahedron")
    porder=np.argsort(match);corder=np.argsort(ci)
    def numeric(v,n):
        q=np.asarray(v)
        if q.dtype.kind not in "iuf" or q.ndim not in (1,2) or q.shape[0]!=n or not np.isfinite(q).all():
            raise ValueError("field must be a finite scalar or component array")
        return q.astype(float)
    pf={k:numeric(mesh.point_data[k],len(mesh.points))[used][porder] for k in point_names}
    cf={k:numeric(mesh.get_cell_data(k,"tetra"),len(t))[corder] for k in cell_names}
    return pf,cf


def _integral(value,cells,volume,point):
    q=value[cells].mean(axis=1) if point else value
    if q.ndim==1:q=q[:,None]
    magnitude=np.abs(value[cells]).mean(axis=1) if point else np.abs(value)
    if magnitude.ndim==1:magnitude=magnitude[:,None]
    return volume@q,volume@magnitude


def _conservation(before,after,old_cells,new_cells,old_v,new_v,point):
    a,scale=_integral(before,old_cells,old_v,point)
    b,_=_integral(after,new_cells,new_v,point)
    error=np.abs(b-a)
    # Bound cancellation using componentwise absolute field integral, not
    # the potentially zero signed integral. Record actual residual.
    bound=2e-12*np.maximum(scale,np.finfo(float).tiny)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(error>bound):
        raise ValueError("reference field integral not conserved")
    return {"before":a.tolist(),"after":b.tolist(),"absolute_error":error.tolist()}


def project(old,new,edges,parents,domain,point_fields,cell_fields):
    """Pure array prolongation on one domain, with independent integral audit."""
    x,c,ids,ci=_domain(old,domain)
    y,t,jds,ji=_domain(new,domain)
    local={int(v):i for i,v in enumerate(ids)}
    cell_local={int(v):i for i,v in enumerate(ci)}
    pmap=[]
    for node in jds:
        if int(node) in local:pmap.append((local[int(node)],local[int(node)]))
        else:
            a,b=edges[int(node)];pmap.append((local[a],local[b]))
    pmap=np.asarray(pmap,dtype=np.int64)
    cmap=np.asarray([cell_local[int(parents[j])] for j in ji],dtype=np.int64)
    pf={};cf={};report={}
    va=old[3].volumes[ci];vb=new[3].volumes[ji]
    for name,v in point_fields.items():
        v=np.asarray(v,float)
        if len(v)!=len(x) or not np.isfinite(v).all():raise ValueError("invalid input point field")
        a=v[pmap[:,0]];b=v[pmap[:,1]]
        q=.5*a+.5*b
        pf[name]=q;report["point:"+name]=_conservation(v,q,c,t,va,vb,True)
    for name,v in cell_fields.items():
        v=np.asarray(v,float)
        if len(v)!=len(c) or not np.isfinite(v).all():raise ValueError("invalid input cell field")
        q=v[cmap]
        cf[name]=[q];report["cell:"+name]=_conservation(v,q,c,t,va,vb,False)
    return meshio.Mesh(y,[("tetra",t)],point_data=pf,cell_data=cf),report


def _names(items):
    if not isinstance(items,list) or any(not isinstance(k,str) or not k or len(k)>128 for k in items) or len(set(items))!=len(items):
        raise ValueError("field names must be distinct nonempty strings")
    return items


def transfer(source,derived,spec_path,destination):
    """Transfer explicit ordered time levels, atomically publish reference VTUs."""
    spec_path=Path(spec_path);spec=load_json(spec_path)
    keys(spec,("version","levels"),("coordinate_tolerance_m",))
    if type(spec["version"]) is not int or spec["version"]!=1:
        raise ValueError("history version must be 1")
    tol=number(spec.get("coordinate_tolerance_m",1e-10),"coordinate_tolerance_m")
    levels=spec["levels"]
    if not isinstance(levels,list) or not 1<=len(levels)<=1000:
        raise ValueError("history must have 1 to 1000 time levels")
    source=Path(source);derived=Path(derived);dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    identities=[_hash(source/"manifest.json"),_hash(derived/"transform.json"),_hash(derived/"mesh"/"manifest.json")]
    old,new,edges,parents=lineage(source,derived)
    names=["all"] if set(old[2])=={10} else ["fluid","solid"]
    dest.parent.mkdir(parents=True,exist_ok=True)
    entries=[];signature=None;previous=None
    with TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-history-") as tmp:
        stage=Path(tmp)/"out";stage.mkdir()
        for index,level in enumerate(levels):
            keys(level,("time","domains"))
            time=number(level["time"],"time",positive=False)
            if previous is not None and time<=previous:raise ValueError("history times must be strictly increasing")
            previous=time
            domains=level["domains"]
            if not isinstance(domains,dict) or set(domains)!=set(names):raise ValueError("history domains differ from source")
            row={"time":time,"domains":{}};schema={}
            for name in names:
                cfg=domains[name];keys(cfg,("path","point_fields","cell_fields"),("coordinate_displacement",))
                pn=_names(cfg["point_fields"]);cn=_names(cfg["cell_fields"])
                if not pn and not cn:raise ValueError("no requested fields")
                disp=cfg.get("coordinate_displacement")
                if disp is not None and not isinstance(disp,str):raise ValueError("invalid displacement name")
                schema[name]=[pn,cn,disp]
                if not isinstance(cfg["path"],str) or not cfg["path"]:
                    raise ValueError("snapshot path must be a nonempty string")
                path=(spec_path.parent/cfg["path"]).resolve(strict=True);digest=_hash(path)
                p,c,_,_=_domain(old,name)
                pf,cf=_arrays(path,p,c,pn,cn,disp,tol)
                schema[name].append({k:list(v.shape[1:]) for k,v in pf.items()})
                schema[name].append({k:list(v.shape[1:]) for k,v in cf.items()})
                mesh,report=project(old,new,edges,parents,name,pf,cf)
                file=f"level-{index:04d}-{name}.vtu"
                meshio.write(stage/file,mesh)
                reread=_read(stage/file)
                if (not np.array_equal(reread.points,mesh.points)
                    or not np.array_equal(reread.get_cells_type("tetra"),mesh.get_cells_type("tetra"))
                    or any(not np.array_equal(reread.point_data[k],v) for k,v in mesh.point_data.items())
                    or any(not np.array_equal(reread.get_cell_data(k,"tetra"),v[0]) for k,v in mesh.cell_data.items())):
                    raise ValueError("transferred history failed exact readback")
                if _hash(path)!=digest:raise ValueError("source snapshot changed during transfer")
                row["domains"][name]={"file":file,"sha256":_hash(stage/file),"source_sha256":digest,
                                     "integrals":report}
            if signature is None:signature=schema
            elif signature!=schema:raise ValueError("field schema changed across history")
            entries.append(row)
        if identities!=[_hash(source/"manifest.json"),_hash(derived/"transform.json"),_hash(derived/"mesh"/"manifest.json")]:
            raise ValueError("source or derived mesh changed")
        report={"format":1,"source_manifest_sha256":identities[0],"transform_sha256":identities[1],
                "target_manifest_sha256":identities[2],"levels":entries,
                "scope":"nested reference P1/P0 transfer; not a solver restart checkpoint"}
        _write_json(stage/"history.json",report)
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return report
