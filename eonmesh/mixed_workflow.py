"""MOPT-29: immutable mixed relocation with a consistent Tet4 companion."""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from . import __version__, bundle, hybrid, mixed_relocate, quality
from .config import keys, load_json, number
from .domains import interface_pairs, split
from .repair import _dominates, _locked

_COPIES = {
    "source_hybrid.json": "hybrid.json",
    "source_tet4_manifest.json": "tet4/manifest.json",
    "source_volume.vtu": "tet4/volume.vtu",
    "source_boundaries.vtu": "tet4/boundaries.vtu",
    "source_quality.json": "quality.json",
    "recipe.json": "recipe.json",
}
_FILES = tuple(dict.fromkeys((*hybrid._FILES, *_COPIES, "proposal.npy",
                             "tet4_input.npz", "mixed_relocation.json")))
_FRACTIONS = (1., .5, .25, .125, .0625, .03125)


def settings(cfg):
    keys(cfg, (), ("passes", "max_moves", "relative_volume", "layer_change", "require_motion"))
    p = dict(passes=cfg.get("passes",2),max_moves=cfg.get("max_moves",1000),
             relative_volume=number(cfg.get("relative_volume",.05),"relative_volume"),
             layer_change=number(cfg.get("layer_change",.2),"layer_change"),
             require_motion=cfg.get("require_motion",False))
    if (type(p["passes"]) is not int or not 1<=p["passes"]<=20
            or type(p["max_moves"]) is not int or not 1<=p["max_moves"]<=100000
            or p["relative_volume"]>1 or p["layer_change"]>.5
            or type(p["require_motion"]) is not bool):
        raise ValueError("invalid mixed workflow controls")
    return p


def _companion_recipe(cfg):
    return {"version":1,"units":"m",
            "geometry":{"type":"tet_mesh","path":"../tet4_input.npz"},
            "quality":cfg.get("quality",{})}


def _source(directory):
    cfg=load_json(directory/"recipe.json")
    hybrid._companion(cfg)
    h=load_json(directory/"source_hybrid.json")
    m=load_json(directory/"source_tet4_manifest.json")
    if h.get("format")!=1 or m.get("format")!=1:
        raise ValueError("mixed relocation requires an original format-1 hybrid bundle")
    for name,original in _COPIES.items():
        if name=="source_hybrid.json":
            continue
        companion_file=original in ("tet4/volume.vtu","tet4/boundaries.vtu")
        hashes=m["sha256"] if companion_file else h["sha256"]
        key=original.removeprefix("tet4/") if companion_file else original
        if _hash(directory/name)!=hashes.get(key):
            raise ValueError("mixed original snapshot hash mismatch: "+name)
    v=bundle._read(directory/"source_volume.vtu")
    b=bundle._read(directory/"source_boundaries.vtu")
    if [c.type for c in v.cells]!=["tetra"] or [c.type for c in b.cells]!=["triangle"]:
        raise ValueError("expected source Tet4/Tri3 companion")
    x,t,r=v.points,v.cells[0].data,v.cell_data["RegionID"][0]
    a=quality.analyze(x,t,r,min_mean_ratio=cfg.get("quality",{}).get("min_mean_ratio",0))
    ids,local=np.unique(a.faces.ravel(),return_inverse=True)
    tags=b.cell_data["BoundaryID"][0]
    if (not np.array_equal(b.point_data["VolumeNodeID"],ids+1)
            or not np.array_equal(b.points,x[ids])
            or not np.array_equal(b.cells[0].data,local.reshape(-1,3))
            or not np.array_equal(b.cell_data["OtherSideID"][0],np.where(a.neighbors>=0,13,0))
            or not np.array_equal(b.cell_data["OwnerRegion"][0],r[a.owners])
            or tags.shape!=(len(a.faces),) or tags.dtype.kind not in "iu"):
        raise ValueError("source companion boundaries differ from geometry")
    domains=split(x,t,r,a,tags)
    pairs=interface_pairs(*domains) if len(domains)==2 else []
    companion=bundle._report(a,domains,pairs,None,r,None)
    _,core,w,wr=hybrid._layout(cfg["geometry"],v)
    report,*_=hybrid._evaluate(x,core,w,wr,cfg,companion)
    if not bundle._consistent(load_json(directory/"source_quality.json"),report):
        raise ValueError("original mixed quality differs from snapshot")
    return cfg,x,t,r,a,tags,core,w,wr


_hash=bundle._hash


def _guard(data,y,p):
    cfg,x,t,r,a,tags,core,w,wr=data
    tr=np.full(len(core),10)
    mixed=mixed_relocate.verify_geometry(x,y,core,w,tr,wr,
        relative_volume=p["relative_volume"],layer_change=p["layer_change"])
    b=quality.analyze(y,t,r,min_mean_ratio=cfg.get("quality",{}).get("min_mean_ratio",0))
    fixed=_locked(x,t,r,None)
    if (not np.array_equal(x[fixed],y[fixed]) or not np.array_equal(a.faces,b.faces)
            or np.any(b.volumes<p["relative_volume"]*a.volumes)):
        raise ValueError("mixed candidate violates companion fixed-node or volume guard")
    for region in np.unique(r):
        mask=r==region
        if (not _dominates(b.mean_ratio[mask],a.mean_ratio[mask])
                or not np.isclose(b.volumes[mask].sum(),a.volumes[mask].sum(),rtol=1e-10,atol=0)):
            raise ValueError("mixed candidate degrades companion quality or regional volume")
    domains=split(y,t,r,b,tags)
    pairs=interface_pairs(*domains) if len(domains)==2 else []
    report=bundle._report(b,domains,pairs,None,r,None)
    # This additionally enforces agreement of actual prism and Tet4
    # regional volumes, and reconstructs physical faces and tags.
    outputs=hybrid._evaluate(y,core,w,wr,cfg,report)
    return dict(mixed,companion_min_before=float(a.mean_ratio.min()),
                companion_min_after=float(b.mean_ratio.min())),outputs


def _choose(data,proposal,p,*,native_info=None):
    _,x,_,_,_,_,core,w,wr=data
    if proposal.shape!=x.shape or not np.isfinite(proposal).all():
        raise ValueError("invalid mixed proposal coordinates")
    # A native proposal already passed its per-family geometry audit. The
    # final candidate must still pass the stricter mixed and companion
    # lower-tail guards. The original local smoother keeps its old contract.
    mixed=(mixed_relocate.verify_geometry(x,proposal,core,w,np.full(len(core),10),wr,
        relative_volume=p["relative_volume"],layer_change=p["layer_change"])
        if native_info is None else native_info)
    if np.array_equal(proposal,x):
        status="stationary" if native_info is None or native_info["native_status"]!="quality_stalled" else "native_stalled"
    else:
        status="companion_stalled"
        for f in _FRACTIONS:
            y=proposal.copy() if f==1. else x+f*(proposal-x)
            if np.array_equal(y,x):
                continue
            try:
                geometry,outputs=_guard(data,y,p)
            except ValueError:
                continue
            return y,dict(status="accepted" if f==1. else "damped",fraction=f,
                          geometry=geometry,proposal_geometry=mixed),outputs
    if p["require_motion"]:
        raise ValueError("no admissible nonzero mixed relocation")
    geometry,outputs=_guard(data,x,p)
    return x.copy(),dict(status=status,fraction=0.,geometry=geometry,
                        proposal_geometry=mixed),outputs


def _companion_arrays(data,y):
    _,_,t,r,a,tags,*_=data
    exterior=a.neighbors<0
    return dict(format=np.array(1,dtype=np.int64),points=y,cells=t,regions=r,
                exterior_faces=a.faces[exterior],exterior_tags=tags[exterior])


def _check_companion(directory,data,y):
    recipe=_companion_recipe(data[0])
    target=directory/"tet4"
    if load_json(target/"recipe.json")!=recipe:
        raise ValueError("mixed companion recipe mismatch")
    expected=_companion_arrays(data,y)
    with np.load(directory/"tet4_input.npz",allow_pickle=False) as raw:
        if set(raw.files)!=set(expected) or any(not np.array_equal(raw[k],v) for k,v in expected.items()):
            raise ValueError("mixed companion input differs from verified coordinates")
    manifest=load_json(target/"manifest.json")
    if manifest.get("source_sha256")!=_hash(directory/"tet4_input.npz"):
        raise ValueError("mixed companion input hash mismatch")
    report=bundle.check(target)
    v=bundle._read(target/"volume.vtu")
    b=bundle._read(target/"boundaries.vtu")
    if (not np.array_equal(v.points,y) or not np.array_equal(v.cells[0].data,data[2])
            or not np.array_equal(v.cell_data["RegionID"][0],data[3])
            or not np.array_equal(b.cell_data["BoundaryID"][0],data[5])):
        raise ValueError("mixed companion topology, coordinates or labels changed")
    return report


def verify(directory):
    """Independently reconstruct a format-2 mixed bundle from saved inputs."""
    directory=Path(directory)
    manifest=load_json(directory/"hybrid.json")
    native=manifest.get("format") in (3,4)
    spatial=manifest.get("format")==4
    if native:
        from . import mixed_native
        files=(*_FILES,*mixed_native.FILES)
        if spatial:
            from . import mixed_metric
            files=(*files,*mixed_metric.FILES)
    else:
        files=_FILES
    if (manifest.get("format") not in (2,3,4) or manifest.get("sha256")!={
            name:_hash(directory/name) for name in files}):
        raise ValueError("mixed relocation manifest hash mismatch")
    if manifest.get("source_hybrid_sha256")!=_hash(directory/"source_hybrid.json"):
        raise ValueError("mixed source manifest mismatch")
    data=_source(directory)
    receipt=load_json(directory/"mixed_relocation.json")
    proposal=np.load(directory/"proposal.npy",allow_pickle=False)
    native_info=None
    if native:
        raw,p,native_info=mixed_native.verify(directory,data,spatial=spatial)
        if not np.array_equal(raw,proposal):
            raise ValueError("native output differs from retained proposal")
    else:
        p=settings(receipt["settings"])
    if p!=receipt["settings"]:
        raise ValueError("noncanonical mixed relocation settings")
    y,reconstructed,outputs=_choose(data,proposal,p,native_info=native_info)
    if not bundle._consistent(receipt,dict(format=3 if spatial else (2 if native else 1),settings=p,**reconstructed)):
        raise ValueError("mixed relocation receipt disagrees with independent geometry")
    companion=_check_companion(directory,data,y)
    report,volume,surface,combined=outputs
    if report["interface_nodes"]!=companion["interface_nodes"]:
        raise ValueError("mixed/companion interface count mismatch")
    hybrid._verify(directory/"volume.vtu",volume)
    hybrid._verify(directory/"boundaries.vtu",surface)
    hybrid._verify(directory/"hybrid.msh",combined)
    report=dict(report,mixed_relocation=reconstructed)
    if not bundle._consistent(load_json(directory/"quality.json"),report):
        raise ValueError("mixed relocation quality report mismatch")
    return report


def optimize(source,destination,cfg=None,*,native=False,metric_bundle=None):
    """Relocate a checked hybrid bundle; publish both native and Tet4 geometry."""
    source=Path(source).resolve(strict=True)
    raw_dest=Path(destination).absolute()
    if raw_dest.exists() or raw_dest.is_symlink():
        raise FileExistsError(raw_dest)
    dest=raw_dest.resolve()
    if source==dest or source in dest.parents:
        raise ValueError("mixed output must be a new directory outside source")
    if load_json(source/"hybrid.json").get("format")!=1:
        raise ValueError("mixed relocation requires original format-1 hybrid bundle")
    identity=_hash(source/"hybrid.json")
    hybrid.check(source)
    if type(native) is not bool:
        raise ValueError("native must be boolean")
    spatial=metric_bundle is not None
    if spatial:
        from . import mixed_metric
        if not native or (cfg is not None and "metric" in cfg):
            raise ValueError("metric bundle requires native optimization without a constant metric override")
        metric_bundle=Path(metric_bundle).resolve(strict=True)
        if metric_bundle==dest or metric_bundle in dest.parents or dest in metric_bundle.parents:
            raise ValueError("mixed output must be separate from metric bundle")
        metric_identity={name:_hash(metric_bundle/name) for name in mixed_metric.FILES}
    if native:
        from . import mixed_native
        p=mixed_native.settings({} if cfg is None else cfg)
        files=(*_FILES,*mixed_native.FILES)
        if spatial:
            files=(*files,*mixed_metric.FILES)
    else:
        p=settings({} if cfg is None else cfg)
        files=_FILES
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".mixed-relocation-",dir=dest.parent) as temp:
        stage=Path(temp)/"publish";stage.mkdir()
        for name,original in _COPIES.items():
            shutil.copyfile(source/original,stage/name)
        if _hash(stage/"source_hybrid.json")!=identity:
            raise ValueError("source changed during mixed snapshot")
        data=_source(stage)
        _,x,_,_,_,_,core,w,wr=data
        native_info=None
        if spatial:
            for name in mixed_metric.FILES:
                shutil.copyfile(metric_bundle/name,stage/name)
                if _hash(stage/name)!=metric_identity[name]:
                    raise ValueError("metric bundle changed during snapshot")
            mixed_metric.load(stage,data,stage/"source_hybrid.json",stage/"source_tet4_manifest.json")
        if native:
            proposal,actual,native_info=mixed_native.propose(stage,data,p,spatial=spatial)
            if actual!=p:
                raise ValueError("native mixed settings changed")
        else:
            proposal,_=mixed_relocate.relocate(x,core,w,np.full(len(core),10),wr,
                **{k:v for k,v in p.items() if k!="require_motion"})
        np.save(stage/"proposal.npy",proposal,allow_pickle=False)
        y,receipt,outputs=_choose(data,proposal,p,native_info=native_info)
        np.savez_compressed(stage/"tet4_input.npz",**_companion_arrays(data,y))
        with TemporaryDirectory(prefix=".recipe-",dir=stage) as folder:
            recipe=Path(folder)/"recipe.json"
            bundle._write_json(recipe,_companion_recipe(data[0]))
            bundle.build(recipe,stage/"tet4")
        _check_companion(stage,data,y)
        report,volume,surface,combined=outputs
        meshio.write(stage/"volume.vtu",volume)
        meshio.write(stage/"boundaries.vtu",surface)
        meshio.write(stage/"hybrid.msh",combined,file_format="gmsh22",binary=False)
        bundle._write_json(stage/"mixed_relocation.json",dict(format=3 if spatial else (2 if native else 1),settings=p,**receipt))
        bundle._write_json(stage/"quality.json",dict(report,mixed_relocation=receipt))
        bundle._write_json(stage/"hybrid.json",dict(format=4 if spatial else (3 if native else 2),eonmesh=__version__,
            source_hybrid_sha256=identity,sha256={name:_hash(stage/name) for name in files}))
        report=verify(stage)
        hybrid.check(source)
        if spatial and any(_hash(metric_bundle/name)!=metric_identity[name] for name in mixed_metric.FILES):
            raise ValueError("mixed metric bundle changed during optimization")
        if _hash(source/"hybrid.json")!=identity or dest.exists() or dest.is_symlink():
            raise ValueError("source or output changed during mixed relocation")
        stage.rename(dest)
    return report
