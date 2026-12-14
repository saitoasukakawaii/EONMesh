"""MOPT-29: source-bound, material-specific recovered metrics for mixed cells.

Reuse the Tet4 companion Hessian recovery. A material's nodal tensor is
averaged on the *native* Tet4/Wedge6 vertices, never on the artificial
companion tetrahedra of a prism. Shared nodes may have different tensors
on different sides. This is frozen conductivity for coordinate diffusion,
not a guaranteed target mesh metric or a new error estimator.
"""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import bundle, hybrid
from .config import keys, load_json
from .domains import label_faces, split
from .partition import _load
from .pde_metric import cell_metrics

FILES = ("mixed_metric.json", "mixed_metric.npz")
_NAMES = {10: "fluid", 20: "solid"}


def _source(source):
    source = Path(source)
    if load_json(source/"hybrid.json").get("format") != 1:
        raise ValueError("mixed metric requires original format-1 hybrid bundle")
    hybrid.check(source)
    cfg = load_json(source/"recipe.json")
    x,t,r,a,tags,anatomy = _load(source/"tet4")
    if anatomy is not None:
        raise ValueError("anatomical mixed metric not supported")
    _,core,w,wr = hybrid._layout(cfg["geometry"],bundle._read(source/"tet4"/"volume.vtu"))
    return cfg,x,t,r,a,tags,core,w,wr


def _domains(data):
    _,x,t,r,a,tags,*_ = data
    return split(x,t,r,a,tags)


def _spd(m):
    a = np.asarray(m)
    if (a.ndim != 3 or a.shape[1:] != (3,3) or not len(a)
            or a.dtype.kind != "f" or not np.isfinite(a).all()
            or not np.array_equal(a,a.transpose(0,2,1))):
        raise ValueError("mixed metric requires finite symmetric floating SPD tensors")
    e = np.linalg.eigvalsh(a)
    if not np.isfinite(e).all() or np.any(e<=0):
        raise ValueError("mixed metric must be SPD")
    return e


def _identities(hybrid_manifest,companion_manifest):
    return (bundle._hash(hybrid_manifest),bundle._hash(companion_manifest))


def _read_recovery(path,domain,identity):
    path = Path(path)
    report,mesh = path/"metric.json",path/"metric.vtu"
    hashes = (bundle._hash(report),bundle._hash(mesh))
    receipt = load_json(report)
    valid_domains = {domain.name}
    if domain.name == "fluid":
        # "all" is permitted only when the original recovery was CFD;
        # the exact domain geometry and companion identity below must agree.
        valid_domains.add("all")
    if (receipt.get("format")!=1 or receipt.get("method")!="topology-local-quadratic-recovery"
            or receipt.get("source_manifest_sha256")!=identity
            or receipt.get("metric_sha256")!=hashes[1]
            or receipt.get("domain") not in valid_domains):
        raise ValueError("recovered metric is not bound to the companion material")
    m=bundle._read(mesh)
    if (not np.array_equal(m.points,domain.points) or [b.type for b in m.cells]!=["tetra"]
            or not np.array_equal(m.cells[0].data,domain.cells)):
        raise ValueError("recovered metric material geometry or topology differs")
    raw=np.asarray(m.point_data["Metric_per_m2"])
    if raw.shape!=(len(domain.points),9):
        raise ValueError("recovered nodal metric count differs")
    raw=raw.reshape(-1,3,3).astype(float)
    _spd(raw)
    if (bundle._hash(report),bundle._hash(mesh))!=hashes:
        raise ValueError("recovery changed during mixed metric read")
    return raw,{"recovery_report_sha256":hashes[0],"nodal_metric_sha256":hashes[1],
                "source_field_sha256":receipt.get("field_sha256"),"recovery_domain":receipt["domain"]}


def _summary(data,arrays):
    out={}
    for d in _domains(data):
        name=d.name
        ids,points,m=(arrays[name+k] for k in ("_ids","_points","_metric"))
        if (ids.dtype.kind not in "iu" or not np.array_equal(ids,d.global_ids)
                or not np.array_equal(points,d.points) or m.shape!=(len(ids),3,3)):
            raise ValueError("mixed metric source material node identity differs")
        e=_spd(m)
        out[name]={"region":int(d.region),"nodes":len(ids),
                   "minimum_eigenvalue":float(e.min()),"maximum_eigenvalue":float(e.max())}
    return out


def load(directory,data,hybrid_manifest,companion_manifest):
    """Recheck retained nodal tensors against immutable original snapshots."""
    directory=Path(directory)
    receipt=load_json(directory/FILES[0])
    keys(receipt,("format","method","source_hybrid_sha256","source_companion_sha256",
                  "metric_sha256","domains","recovery"))
    identities=_identities(hybrid_manifest,companion_manifest)
    if (receipt["format"]!=1 or receipt["method"]!="material-nodal-spd-mean"
            or (receipt["source_hybrid_sha256"],receipt["source_companion_sha256"])!=identities
            or receipt["metric_sha256"]!=bundle._hash(directory/FILES[1])):
        raise ValueError("mixed metric source identity or archive hash mismatch")
    names=[d.name for d in _domains(data)]
    with np.load(directory/FILES[1],allow_pickle=False) as f:
        if set(f.files)!={name+k for name in names for k in ("_ids","_points","_metric")}:
            raise ValueError("mixed metric archive material set differs")
        arrays={k:f[k] for k in f.files}
    summary=_summary(data,arrays)
    if not bundle._consistent(receipt["domains"],summary) or set(receipt["recovery"])!=set(names):
        raise ValueError("mixed metric material summary differs")
    for name,record in receipt["recovery"].items():
        keys(record,("recovery_report_sha256","nodal_metric_sha256","source_field_sha256","recovery_domain"))
        for k in ("recovery_report_sha256","nodal_metric_sha256"):
            digest=record[k]
            if not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("invalid recorded recovery identity")
        if record["recovery_domain"] not in ({name,"all"} if len(names)==1 else {name}):
            raise ValueError("invalid recovered material scope")
        field=record["source_field_sha256"]
        if field is not None and (not isinstance(field,str) or len(field)!=64 or any(c not in "0123456789abcdef" for c in field)):
            raise ValueError("invalid recorded scalar field identity")
    return arrays,receipt


def cell_tensors(data,records,arrays):
    """Return physical cell ID -> SPD tensor in native element order."""
    _summary(data,arrays)
    n=len(data[1])
    maps={}
    for d in _domains(data):
        m=arrays[d.name+"_metric"]
        local=np.full(n,-1,dtype=np.intp)
        local[d.global_ids]=np.arange(len(d.global_ids))
        maps[int(d.region)]=(m,local)
    result={}
    for tag,(m,local) in maps.items():
        for kind in (4,6):
            rows=[(eid,ids) for eid,(k,r,ids) in records.items() if k==kind and r==tag]
            # Bound temporary N*6*3*3 storage. cell_metrics supports both
            # element widths through the arithmetic vertex average.
            for start in range(0,len(rows),32768):
                block=rows[start:start+32768]
                ids=np.asarray([v for _,v in block],dtype=np.intp)-1
                if np.any(ids<0) or np.any(ids>=n):
                    raise ValueError("mixed metric native vertex outside source")
                selected=local[ids]
                if np.any(selected<0):
                    raise ValueError("native mixed cell crosses metric material")
                values=cell_metrics(m,selected)
                for (eid,_),value in zip(block,values):
                    result[eid]=value
    if set(result)!={eid for eid,(k,_,_) in records.items() if k in (4,6)}:
        raise ValueError("incomplete native mixed cell metric coverage")
    return result


def export(source,destination,*,fluid,solid=None):
    """Convert source-bound per-domain recovered metric snapshots."""
    source=Path(source).resolve(strict=True)
    raw=Path(destination).absolute()
    if raw.exists() or raw.is_symlink():
        raise FileExistsError(raw)
    dest=raw.resolve()
    recovery={"fluid":Path(fluid).resolve(strict=True)}
    if solid is not None:
        recovery["solid"]=Path(solid).resolve(strict=True)
    for p in (source,*recovery.values()):
        if p==dest or p in dest.parents or dest in p.parents:
            raise ValueError("mixed metric output must be separate from inputs")
    h=source/"hybrid.json";c=source/"tet4"/"manifest.json"
    identity=_identities(h,c)
    data=_source(source);domains=_domains(data)
    if set(recovery)!={d.name for d in domains}:
        raise ValueError("mixed metric requires exactly one recovery per material")
    arrays={};origins={}
    for d in domains:
        m,origin=_read_recovery(recovery[d.name],d,identity[1])
        if len(domains)>1 and origin["recovery_domain"]!=d.name:
            raise ValueError("FSI requires separate fluid and solid recovery")
        arrays[d.name+"_ids"]=d.global_ids
        arrays[d.name+"_points"]=d.points
        arrays[d.name+"_metric"]=m
        origins[d.name]=origin
    summary=_summary(data,arrays)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".mixed-metric-",dir=dest.parent) as temp:
        stage=Path(temp)/"metric";stage.mkdir()
        np.savez_compressed(stage/FILES[1],**arrays)
        receipt={"format":1,"method":"material-nodal-spd-mean",
                 "source_hybrid_sha256":identity[0],"source_companion_sha256":identity[1],
                 "metric_sha256":bundle._hash(stage/FILES[1]),
                 "domains":summary,"recovery":origins}
        bundle._write_json(stage/FILES[0],receipt)
        load(stage,data,h,c)
        hybrid.check(source)
        if _identities(h,c)!=identity or dest.exists() or dest.is_symlink():
            raise ValueError("mixed metric source or output changed")
        for name,p in recovery.items():
            if (bundle._hash(p/"metric.json")!=origins[name]["recovery_report_sha256"]
                    or bundle._hash(p/"metric.vtu")!=origins[name]["nodal_metric_sha256"]):
                raise ValueError("recovery changed during mixed metric export")
        stage.rename(dest)
    return receipt


def main():
    import argparse
    import json

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--fluid",type=Path,required=True)
    parser.add_argument("--solid",type=Path)
    parser.add_argument("-o","--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(export(args.source,args.out,fluid=args.fluid,solid=args.solid),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    main()
