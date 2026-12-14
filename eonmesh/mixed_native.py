"""MOPT-29: source-bound native Tet4/Prism6 PDE proposal and receipt audit.

Only the trusted process environment selects the local PETSc executable and
MPI launcher. The caller retains responsibility for the full companion mesh
acceptance; no flow solve or remapping of physical fields is performed.
"""
import os
import shutil
from pathlib import Path

import numpy as np

from . import bundle, hybrid, mixed_relocate, quality
from .config import keys, load_json, number
from .pdeopt import _invoke, _launcher

VERSION = "eonsim-meshopt-mixed protocol 1 EONMETRIC 2"
FILES = ("native_input.msh", "native_metric.eonmetric", "native_output.msh",
         "native_report.json", "native_settings.json")
_STATUSES = {"all_nodes_fixed", "stationary", "quality_stalled",
             "stationary_solution", "damped_solution"}


def settings(cfg):
    keys(cfg, (), ("ranks", "timeout", "weight_power", "relative_volume",
                   "layer_change", "require_motion", "metric"))
    p = {
        "ranks": cfg.get("ranks", 1),
        "timeout": number(cfg.get("timeout", 240), "timeout"),
        "weight_power": number(cfg.get("weight_power", .5), "weight_power", positive=False),
        "relative_volume": number(cfg.get("relative_volume", .05), "relative_volume"),
        "layer_change": number(cfg.get("layer_change", .2), "layer_change"),
        "require_motion": cfg.get("require_motion", False),
    }
    metric = cfg.get("metric", [1,0,0,0,1,0,0,0,1])
    if not isinstance(metric, list) or len(metric) != 9:
        raise ValueError("mixed metric requires nine row-major SPD entries")
    p["metric"] = [number(v, "metric", positive=False) for v in metric]
    a = np.array(p["metric"]).reshape(3,3)
    if (not np.array_equal(a,a.T) or np.min(np.linalg.eigvalsh(a)) <= 0
            or not np.isfinite(np.linalg.eigvalsh(a)).all()):
        raise ValueError("mixed metric must be SPD")
    if (type(p["ranks"]) is not int or not 1 <= p["ranks"] <= 64
            or p["timeout"] > 420 or not 0 <= p["weight_power"] <= 2
            or p["relative_volume"] > 1 or p["layer_change"] > .5
            or type(p["require_motion"]) is not bool):
        raise ValueError("invalid native mixed optimizer settings")
    return p


def _records(data):
    cfg,x,t,r,a,tags,core,w,wr = data
    tr = np.full(len(core),10,dtype=int)
    ids,idx = np.unique(core,return_inverse=True)
    ca = quality.analyze(x[ids],idx.reshape(-1,4),tr)
    faces,ft,other,_ = hybrid._boundaries(x,ids[ca.faces],w,wr,cfg["geometry"])
    records={}
    for kind,block,labels,interior in zip((2,3),faces,ft,other):
        for face,tag,second in zip(block,labels,interior):
            # read_gmsh3d expects exterior only; native cell regions retain
            # the shared material trace and determine its locked nodes.
            if second==0:
                records[len(records)+1]=(kind,int(tag),tuple(int(i)+1 for i in face))
    for kind,block,labels in ((4,core,tr),(6,w,wr)):
        for cell,tag in zip(block,labels):
            records[len(records)+1]=(kind,int(tag),tuple(int(i)+1 for i in cell))
    return records


def _mesh_text(x,records):
    rows=["$MeshFormat","2.2 0 8","$EndMeshFormat","$Nodes",str(len(x))]
    rows += [" ".join((str(i+1),*(format(v,".17g") for v in p))) for i,p in enumerate(x)]
    rows += ["$EndNodes","$Elements",str(len(records))]
    for eid,(kind,tag,ids) in records.items():
        rows.append(" ".join(map(str,(eid,kind,2,tag,tag,*ids))))
    return "\n".join([*rows,"$EndElements",""])


def _metric_text(x,records,p,*,tensors=None):
    cells=[(eid,tag,ids) for eid,(kind,tag,ids) in records.items() if kind in (4,6)]
    rows=["EONMETRIC 2",f"nodes {len(x)}"]
    rows += [" ".join((str(i+1),*(format(v,".17g") for v in q))) for i,q in enumerate(x)]
    rows += [f"cells {len(cells)}"]
    if tensors is not None and set(tensors)!={eid for eid,_,_ in cells}:
        raise ValueError("native mixed metric cell IDs differ")
    for eid,tag,ids in cells:
        tensor=p["metric"] if tensors is None else tensors[eid].ravel()
        metric=tuple(format(v,".17g") for v in tensor)
        rows.append(" ".join(map(str,(eid,tag,len(ids),*ids,*metric))))
    return "\n".join([*rows,"end",""])


def _read_mesh(path,x,records):
    lines=path.read_text(encoding="utf8").splitlines()
    if lines[:3]!=["$MeshFormat","2.2 0 8","$EndMeshFormat"]:
        raise ValueError("native mixed output requires ASCII Gmsh 2.2")
    def section(name):
        a,b=lines.index("$"+name),lines.index("$End"+name)
        if lines.count("$"+name)!=1 or lines.count("$End"+name)!=1 or b-a-2!=int(lines[a+1]):
            raise ValueError("invalid native mixed MSH section")
        return [v.split() for v in lines[a+2:b]]
    y=np.empty_like(x)
    seen=set()
    for row in section("Nodes"):
        if len(row)!=4:
            raise ValueError("invalid native mixed node")
        i=int(row[0])
        if i in seen or not 1<=i<=len(x):
            raise ValueError("native mixed node identity mismatch")
        seen.add(i);y[i-1]=list(map(float,row[1:]))
    if len(seen)!=len(x) or not np.isfinite(y).all():
        raise ValueError("incomplete or nonfinite native mixed coordinates")
    found={}
    for row in section("Elements"):
        v=list(map(int,row))
        if len(v)<5 or v[0] in found or v[2]!=2 or v[3]!=v[4]:
            raise ValueError("invalid native mixed element record")
        found[v[0]]=(v[1],v[3],tuple(v[5:]))
    if found.keys()!=records.keys():
        raise ValueError("native mixed element identity mismatch")
    for i,(kind,tag,ids) in records.items():
        k,t,a=found[i]
        # The native reader may rotate or reverse an exterior face cycle;
        # volume connectivity remains strictly in original reference order.
        if kind in (2,3):
            reverse=ids[::-1]
            valid=any(a==s[j:]+s[:j] for s in (ids,reverse) for j in range(len(s)))
        else:
            valid=a==ids
        if (k,t)!=(kind,tag) or not valid:
            raise ValueError("native mixed topology or physical label mismatch")
    return y


def _family(x,core,w,wr):
    tv,tq=quality._metrics(x,core)
    wv,wq,wh=mixed_relocate._wedge_quality(x,w)
    wj,_=hybrid._wedge_metrics(x,w)
    groups=[]
    for tag in sorted(set(wr.tolist())|{10}):
        for width,r,v,q,j in ((4,np.full(len(core),10),tv,tq,6*tv),
                               (6,wr,wv,wq,wj)):
            mask=r==tag
            if mask.any():
                groups.append({"physical_tag":int(tag),"vertices":width,"cells":int(mask.sum()),
                               "minimum":float(q[mask].min()),"mean":float(q[mask].mean()),
                               "volume":float(v[mask].sum()),"minimum_jacobian":float(j[mask].min())})
    return groups,(tv,wv),(6*tv,wj),wh


def audit(data,y,p,receipt):
    """Recompute actual mixed geometry and compare the reported acceptance."""
    _,x,_,_,_,_,core,w,wr=data
    if y.shape!=x.shape or not np.isfinite(y).all():
        raise ValueError("invalid native mixed proposal")
    fixed=sorted(mixed_relocate._locked(core,w,np.full(len(core),10),wr))
    if not np.array_equal(x[fixed],y[fixed]):
        raise ValueError("native mixed solver moved a locked vertex")
    before,v0,j0,h0=_family(x,core,w,wr)
    after,v1,j1,h1=_family(y,core,w,wr)
    height=float(np.max(np.abs(h1/h0-1)))
    if any(np.any(b<p["relative_volume"]*a*(1-1e-12)) for a,b in zip(v0+j0,v1+j1)) or height>p["layer_change"]+1e-12:
        raise ValueError("native mixed volume, Jacobian or layer guard failed")
    if any(b["minimum"]+1e-12<a["minimum"] or b["mean"]+1e-12<a["mean"]
           for a,b in zip(before,after)):
        raise ValueError("native mixed per-family quality degraded")
    for tag in {q["physical_tag"] for q in before}:
        a=sum(q["volume"] for q in before if q["physical_tag"]==tag)
        b=sum(q["volume"] for q in after if q["physical_tag"]==tag)
        if not np.isclose(a,b,rtol=1.1e-10,atol=0):
            raise ValueError("native mixed material volume changed")
    if (receipt.get("protocol")!=1 or receipt.get("method")!="mixed-elliptic"
            or type(receipt.get("ranks")) is not int or receipt["ranks"]!=p["ranks"]
            or receipt.get("nodes")!=len(x) or receipt.get("cells")!=len(core)+len(w)
            or receipt.get("metric_cells")!=len(core)+len(w)
            or receipt.get("status") not in _STATUSES):
        raise ValueError("invalid native mixed receipt identity")
    for k in ("linear_iterations","rejected_steps"):
        if type(receipt.get(k)) is not int or receipt[k]<0:
            raise ValueError("invalid native mixed solver counters")
    for name,expected in (("before",before),("after",after)):
        rows=receipt.get(name)
        if not isinstance(rows,list) or len(rows)!=len(expected):
            raise ValueError("native mixed receipt family count mismatch")
        for actual,q in zip(rows,expected):
            keys(actual,q.keys())
            for k,v in q.items():
                if type(v) is int:
                    if type(actual[k]) is not int or actual[k]!=v:
                        raise ValueError("native mixed family identity mismatch")
                elif not np.isclose(number(actual[k],k),v,rtol=2e-10,atol=0):
                    raise ValueError("native mixed family geometry mismatch")
    initial=number(receipt.get("energy_before"),"energy_before",positive=False)
    final=number(receipt.get("energy_after"),"energy_after",positive=False)
    fraction=number(receipt.get("step_fraction"),"step_fraction",positive=False)
    reported_height=number(receipt.get("max_relative_layer_change"),"max_relative_layer_change",positive=False)
    moved=not np.array_equal(x,y)
    if (initial<0 or final<0 or final>initial+1e-12*max(1.,abs(initial))
            or not 0<=fraction<=1 or (fraction>0)!=moved
            or reported_height<0 or not np.isclose(reported_height,height,rtol=1e-9,atol=1e-12)
            or (receipt["status"] in ("stationary_solution","damped_solution"))!=moved
            or (receipt["status"]=="stationary_solution" and fraction!=1)
            or (receipt["status"]=="damped_solution" and not 0<fraction<1)):
        raise ValueError("native mixed receipt motion or energy mismatch")
    return {"before":before,"after":after,"max_relative_layer_change":height,
            "moved_nodes":int(np.count_nonzero(np.any(x!=y,axis=1))),
            "locked_nodes":len(fixed),"native_status":receipt["status"],
            "energy_independently_reconstructed":False}


def _backend():
    executable=shutil.which(os.environ.get("EONSIM_MESHOPT_MIXED","eonsim-meshopt-mixed"))
    if executable is None:
        raise ValueError("install eonsim-meshopt-mixed or set EONSIM_MESHOPT_MIXED")
    path=Path(executable).resolve(strict=True)
    if _invoke([str(path),"--version"],15)!=VERSION:
        raise ValueError("incompatible native mixed optimizer protocol")
    return path,bundle._hash(path)


def _spatial(stage,data,records):
    from . import mixed_metric
    arrays,receipt=mixed_metric.load(stage,data,stage/"source_hybrid.json",stage/"source_tet4_manifest.json")
    return mixed_metric.cell_tensors(data,records,arrays),receipt


def propose(stage,data,cfg,*,spatial=False):
    """Invoke once; keep original native input, output and receipts in stage."""
    p=settings(cfg);x=data[1];records=_records(data)
    if p["ranks"]>len(data[6])+len(data[7]):
        raise ValueError("native mixed rank count exceeds cell count")
    exe,digest=_backend()
    (stage/FILES[0]).write_text(_mesh_text(x,records),encoding="ascii")
    tensors,_=_spatial(stage,data,records) if spatial else (None,None)
    (stage/FILES[1]).write_text(_metric_text(x,records,p,tensors=tensors),encoding="ascii")
    out=stage/"native-run"
    cmd=[str(exe),"--input",str(stage/FILES[0]),"--output",str(out),
         "--metric-file",str(stage/FILES[1]),"--weight-power",str(p["weight_power"]),
         "--min-relative-volume",str(p["relative_volume"]),"--max-layer-change",str(p["layer_change"])]
    if p["ranks"]>1:
        cmd=[str(_launcher()),"-n",str(p["ranks"]),*cmd,"--partition-dir",str(stage/"native-parts")]
    _invoke(cmd,p["timeout"])
    if bundle._hash(exe)!=digest:
        raise ValueError("native mixed executable changed during solve")
    shutil.move(out/"optimized.msh",stage/FILES[2])
    shutil.move(out/"report.json",stage/FILES[3])
    shutil.rmtree(out)
    if (stage/"native-parts").exists():
        shutil.rmtree(stage/"native-parts")
    bundle._write_json(stage/FILES[4],{"format":2 if spatial else 1,"settings":p,"backend_sha256":digest})
    return verify(stage,data,spatial=spatial)


def verify(stage,data,*,spatial=False):
    """Validate retained native proposal; never invoke executable or MPI."""
    identity=load_json(stage/FILES[4])
    keys(identity,("format","settings","backend_sha256"))
    digest=identity["backend_sha256"]
    if identity["format"]!=(2 if spatial else 1) or not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid native mixed backend identity")
    p=settings(identity["settings"])
    if p!=identity["settings"]:
        raise ValueError("noncanonical native mixed settings")
    records=_records(data);x=data[1]
    if spatial and p["metric"]!=[1.,0.,0.,0.,1.,0.,0.,0.,1.]:
        raise ValueError("spatial mixed metric excludes a constant tensor override")
    tensors,metric_receipt=_spatial(stage,data,records) if spatial else (None,None)
    if ((stage/FILES[0]).read_text(encoding="ascii")!=_mesh_text(x,records)
            or (stage/FILES[1]).read_text(encoding="ascii")!=_metric_text(x,records,p,tensors=tensors)):
        raise ValueError("native mixed source or metric deck differs from snapshot")
    y=_read_mesh(stage/FILES[2],x,records)
    info=audit(data,y,p,load_json(stage/FILES[3]))
    if spatial:
        info["metric_mode"]="material-nodal-spd-mean"
        info["metric_archive_sha256"]=metric_receipt["metric_sha256"]
    return y,p,info
