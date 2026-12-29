"""Immutable derived Tet4 bundle with source-linked transformation evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from .bundle import build,check,_hash,_write_json,_read
from .config import load_json
from .partition import _load
from .quality import analyze
from .domains import label_faces,split,interface_pairs
from .topology import audit_domains, source_components
from .derived import tet_recipe, check_recipe


def _input(source):
    source=Path(source)
    if (source/"hybrid.json").exists() or (source/"prisms.json").exists():
        raise ValueError("transform requires a pure Tet4 bundle; mixed metadata would be lost")
    data=_load(source)
    if data[-1] is not None:
        raise ValueError("transform does not yet transport anatomical cell labels")
    return data


def _boundary(a,r,tags):
    return {tuple(sorted(f)):(int(r[o]),int(r[n]) if n>=0 else 0,int(tag))
            for f,o,n,tag in zip(a.faces,a.owners,a.neighbors,tags)}


def _expected_boundary(old,history):
    """Reconstruct interface triangles independently from recorded splits.

    Exterior faces remain identical; an internal material face may be
    partitioned into exactly two triangles with the same material owners.
    """
    x,c,reg,a,tags,_=old
    original=_boundary(a,reg,tags)
    from itertools import combinations
    from .refine import edge_sets
    ext,interface=edge_sets(a)
    mids={}
    for step in history:
        edge=tuple(step["edge"])
        if edge in ext:raise ValueError("refinement changed exterior edge")
        if edge in interface:
            if edge in mids:raise ValueError("duplicate interface split")
            mids[edge]=step["midpoint"]
    expected={}
    for face,labels in original.items():
        matches=[(edge,mids[edge]) for edge in combinations(face,2) if edge in mids]
        if len(matches)>1:raise ValueError("multiple splits on protected face in one pass")
        if not matches:
            expected[face]=labels
        else:
            if labels[1]==0:raise ValueError("exterior refinement is not supported")
            (u,v),mid=matches[0]
            w=next(i for i in face if i not in (u,v))
            expected[tuple(sorted((u,mid,w)))]=labels
            expected[tuple(sorted((mid,v,w)))]=labels
    return expected


def _verify_geometry(old,p,t,r,method,floor,history=(),*,fluid_components=1):
    x,c,reg,a,tags,_=old
    if (len(p)<len(x) or not np.array_equal(p[:len(x)],x) or
            method=="flips" and len(p)!=len(x)):
        raise ValueError("transform moved original vertices")
    q=analyze(p,t,r,min_mean_ratio=0)
    original=_expected_boundary(old,history) if method=="refine" else _boundary(a,reg,tags)
    try:newtags=np.array([original[tuple(sorted(f))][2] for f in q.faces],dtype=np.int64)
    except KeyError as exc:raise ValueError("transform changed protected faces") from exc
    if _boundary(q,r,newtags)!=original:
        raise ValueError("transform changed protected face owners or labels")
    if set(q.report["regions"])!=set(a.report["regions"]):
        raise ValueError("transform changed material regions")
    for key,v in a.report["regions"].items():
        now=q.report["regions"][key]
        if not np.isclose(now["volume"]["sum"],v["volume"]["sum"],rtol=1e-12,atol=0):
            raise ValueError("transform changed region volume")
        if method=="flips" and any(now["mean_ratio"][k]+1e-12<v["mean_ratio"][k]
                                   for k in ("min","p05","mean")):
            raise ValueError("flip degraded regional quality")
        if now["mean_ratio"]["min"]+1e-12<min(floor,v["mean_ratio"]["min"]):
            raise ValueError("transform dropped below permitted quality floor")
    domains=split(p,t,r,q,newtags)
    if not audit_domains(domains,geometry=tet_recipe(fluid_components=fluid_components)["geometry"])["strict_pass"]:
        raise ValueError("transformed topology failed")
    if len(domains)==2:interface_pairs(*domains)
    return q,newtags


def _canonical(t,r):
    return sorted((int(label),*sorted(map(int,cell))) for cell,label in zip(t,r))


def _replay(old,p,t,r,method,history,config,marked):
    """Validate selected operations, not rerun the candidate search."""
    x,c,reg,a,tags,_=old
    floor=config["min_quality"]
    if method=="flips":
        from .cavity import admissible,_pierces
        if len(history)>config["max_operations"]:raise ValueError("flip operation budget exceeded")
        cells=set(_canonical(c,reg))
        for step in history:
            label=step["region"]
            u=np.asarray(step["old_cells"]);v=np.asarray(step["new_cells"])
            if (type(label) is not int or label not in set(reg) or u.ndim!=2 or v.ndim!=2
                    or u.shape[1]!=4 or v.shape[1]!=4 or u.dtype.kind not in "iu" or v.dtype.kind not in "iu"):
                raise ValueError("invalid flip connectivity or region")
            sizes={"2-3":(2,3),"3-2":(3,2),"4-4":(4,4)}
            if step["kind"] not in sizes or (len(u),len(v))!=sizes[step["kind"]]:
                raise ValueError("invalid flip arity")
            if min(u.min(),v.min())<0 or max(u.max(),v.max())>=len(x):
                raise ValueError("flip index out of range")
            before=set(_canonical(u,[label]*len(u)));after=set(_canonical(v,[label]*len(v)))
            if not before<=cells or (cells-before)&after or len(before)!=len(u) or len(after)!=len(v):
                raise ValueError("flip history does not reconstruct cavity")
            other=cells-before
            if step["kind"]=="4-4":
                if not config.get("enable_44",False):
                    raise ValueError("octahedral flip not enabled")
                from .cavity44 import verify_swap

                old_edge,new_edge=map(set,verify_swap(x,u,v))
                if any(old_edge<=set(row[1:]) for row in other):
                    raise ValueError("octahedral flip does not cover its edge star")
                forbidden=new_edge
            else:
                if step["kind"]=="2-3":
                    face=set(u[0])&set(u[1]);apex=set(u.ravel())-face
                else:
                    face=set(v[0])&set(v[1]);apex=set(v.ravel())-face
                if len(face)!=3 or len(apex)!=2 or not _pierces(x,sorted(face),*sorted(apex)):
                    raise ValueError("invalid bipyramid geometry")
                from itertools import combinations
                apex_pair=tuple(sorted(apex))
                expected2={frozenset((*face,d)) for d in apex_pair}
                expected3={frozenset((*apex_pair,*e)) for e in combinations(sorted(face),2)}
                two,three=(u,v) if step["kind"]=="2-3" else (v,u)
                if {frozenset(c) for c in two}!=expected2 or {frozenset(c) for c in three}!=expected3:
                    raise ValueError("flip connectivity is not a bistellar bipyramid")
                forbidden=apex if step["kind"]=="2-3" else face
            if any(forbidden<=set(row[1:]) for row in other):
                raise ValueError("flip introduces a preexisting simplex outside its cavity")
            gain=admissible(x,u,v,floor)
            if gain is None or not np.isclose(gain,step["min_gain"],rtol=1e-12,atol=0):
                raise ValueError("invalid flip quality gain")
            cells=(cells-before)|after
        if cells!=set(_canonical(t,r)) or len(cells)!=len(t):
            raise ValueError("flip history differs from final mesh")
    else:
        from .refine import _children,edge_sets,eligible
        from .partition import partition_cells
        from itertools import combinations
        if len(history)>config["max_edges"] or len(p)!=len(x)+len(history):
            raise ValueError("invalid refinement operation budget")
        owner=partition_cells(x,c,config["parts"])
        exterior,interface=edge_sets(a)
        replacements={}
        edges={tuple(step["edge"]):[] for step in history}
        for ci,cell in enumerate(c.tolist()):
            for edge in combinations(sorted(cell),2):
                if edge in edges:edges[edge].append(ci)
        marked_set=set(marked)
        for i,step in enumerate(history):
            edge=tuple(step["edge"]);mid=step["midpoint"]
            if len(edge)!=2 or not 0<=edge[0]<edge[1]<len(x) or not eligible(edge,exterior,interface,config["edge_policy"]) or mid!=len(x)+i:
                raise ValueError("invalid protected refinement edge")
            ids=edges[edge]
            if (not ids or ids!=step["cells"] or set(ids)&replacements.keys()
                    or not set(ids)&marked_set
                    or (edge in interface and set(reg[ids])!={10,20})
                    or (edge not in interface and len(set(reg[ids]))!=1)
                    or step["owner_partitions"]!=sorted(set(int(v) for v in owner[ids]))
                    or not np.array_equal(p[mid],(x[edge[0]]+x[edge[1]])*.5)):
                raise ValueError("refinement history does not cover complete edge star")
            for ci in ids:
                new=_children(c[ci:ci+1],edge,mid)
                from .quality import _metrics
                vol,quality=_metrics(p,new)
                if min(quality)<floor or not np.isclose(vol.sum(),a.volumes[ci],rtol=1e-12,atol=0):
                    raise ValueError("invalid refined child volume or quality")
                replacements[ci]=new
        expected=[];labels=[]
        for ci,cell in enumerate(c):
            block=replacements.get(ci,[cell]);expected.extend(block);labels.extend([reg[ci]]*len(block))
        if _canonical(expected,labels)!=_canonical(t,r):
            raise ValueError("refinement history differs from final mesh")


def transform(source,destination,method,config,marked=None,*,evaluator=None):
    source=Path(source);dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    old=_input(source);p,t,r,a,tags,_=old
    identity=_hash(source/"manifest.json")
    if method=="flips":
        from .cavity import improve,settings
        cfg=settings(config);t,r,history=improve(p,t,r,cfg);marked=[]
    elif method=="refine":
        from .refine import refine,settings
        cfg=settings(config)
        if not isinstance(marked,dict) or marked.get("source_manifest_sha256")!=identity:
            raise ValueError("marking receipt must identify the source manifest")
        marked=np.asarray(marked["marked_cell_ids"])
        if marked.dtype.kind not in "iu":raise ValueError("invalid one-based marked cell IDs")
        marked=(marked-1).tolist()
        p,t,r,history=refine(p,t,r,np.asarray(marked),cfg,evaluator=evaluator)
    else:raise ValueError("unknown transform method")
    count=source_components(source)
    q,newtags=_verify_geometry(old,p,t,r,method,cfg["min_quality"],history,fluid_components=count)
    _replay(old,p,t,r,method,history,cfg,marked)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-transform-") as tmp:
        stage=Path(tmp)/"derived";stage.mkdir()
        ext=q.neighbors<0
        np.savez_compressed(stage/"mesh.npz",format=np.array(1),points=p,cells=t,regions=r,
                            exterior_faces=q.faces[ext],exterior_tags=newtags[ext])
        recipe=tet_recipe(fluid_components=count)
        _write_json(stage/"recipe.json",recipe)
        quality=build(stage/"recipe.json",stage/"mesh")
        receipt={"format":1,"method":method,"settings":cfg,"source_manifest_sha256":identity,
                 "input_tetrahedra":len(old[1]),"output_tetrahedra":len(t),"operations":history,
                 "marked_cell_ids":[i+1 for i in marked],"npz_sha256":_hash(stage/"mesh.npz"),
                 "output_manifest_sha256":_hash(stage/"mesh"/"manifest.json")}
        _write_json(stage/"transform.json",receipt)
        verify(source,stage)
        if _hash(source/"manifest.json")!=identity:raise ValueError("source changed during transform")
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return receipt


def verify(source,directory):
    source=Path(source);directory=Path(directory)
    old=_input(source)
    rec=load_json(directory/"transform.json")
    if (rec.get("format")!=1 or rec.get("source_manifest_sha256")!=_hash(source/"manifest.json")
            or rec.get("npz_sha256")!=_hash(directory/"mesh.npz")
            or rec.get("output_manifest_sha256")!=_hash(directory/"mesh"/"manifest.json")):
        raise ValueError("transform provenance mismatch")
    method=rec["method"]
    if method=="flips":from .cavity import settings
    elif method=="refine":from .refine import settings
    else:raise ValueError("unknown transform method")
    cfg=settings(rec["settings"])
    count=source_components(source)
    check_recipe(directory,fluid_components=count)
    check(directory/"mesh")
    p,t,r,q,tags,anatomy=_load(directory/"mesh")
    rebuilt,newtags=_verify_geometry(old,p,t,r,method,cfg["min_quality"],rec["operations"],fluid_components=count)
    if not np.array_equal(tags,newtags):raise ValueError("derived boundary labels mismatch")
    if (rec["input_tetrahedra"]!=len(old[1]) or rec["output_tetrahedra"]!=len(t)
            or load_json(directory/"mesh"/"manifest.json")["source_sha256"]!=rec["npz_sha256"]):
        raise ValueError("derived manifest mismatch")
    from .tet_mesh import generate
    x,c,regions,external=generate({"type":"tet_mesh","path":"mesh.npz"},1.,directory/"mesh.npz")
    if not (np.array_equal(x,p) and np.array_equal(c,t) and np.array_equal(regions,r)
            and np.array_equal(label_faces(rebuilt,external),tags)):
        raise ValueError("derived NPZ differs from published mesh")
    marks=rec["marked_cell_ids"]
    if any(type(i) is not int or not 1<=i<=len(old[1]) for i in marks) or len(set(marks))!=len(marks):
        raise ValueError("invalid marked cell identities")
    _replay(old,p,t,r,method,rec["operations"],cfg,[i-1 for i in marks])
    return rec
