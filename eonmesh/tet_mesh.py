"""Strict explicit Tet4 exchange format for derived meshes (SI/recipe units)."""
import numpy as np

from .schema import keys
from .topology import declared_components


def generate(config,scale,source, *, report=None):
    keys(config,("type","path"),("fluid_components","untangle","boundary_layer","insertion"))
    if config["type"]!="tet_mesh" or source is None:
        raise ValueError("tet_mesh requires source NPZ")
    count = declared_components(config)
    with np.load(source,allow_pickle=False) as data:
        if len(data.files)!=6 or set(data.files)!={"format","points","cells","regions","exterior_faces","exterior_tags"}:
            raise ValueError("invalid explicit Tet4 NPZ fields")
        v=data["format"]
        if v.shape!=() or v.dtype.kind not in "iu" or v.item()!=1:
            raise ValueError("unsupported Tet4 NPZ format")
        p,t,r,f,tags=(data[k] for k in ("points","cells","regions","exterior_faces","exterior_tags"))
    if (p.ndim!=2 or p.shape[1]!=3 or p.dtype.kind not in "iuf" or not len(p)
            or t.ndim!=2 or t.shape[1]!=4 or t.dtype.kind not in "iu" or not len(t)
            or r.shape!=(len(t),) or r.dtype.kind not in "iu" or not set(r)<={10,20} or 10 not in r
            or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in "iu" or not len(f)
            or tags.shape!=(len(f),) or tags.dtype.kind not in "iu"):
        raise ValueError("invalid explicit Tet4 arrays")
    if min(t.min(),f.min())<0 or max(t.max(),f.max())>=len(p):
        raise ValueError("explicit Tet4 index out of range")
    k=np.sort(f,axis=1)
    if np.any(k[:,1:]==k[:,:-1]) or len(np.unique(k,axis=0))!=len(k):
        raise ValueError("duplicate or degenerate exterior face")
    if not all(x in (1,2,3,11,12,14) or 100<=x<=2147483647 for x in tags.tolist()):
        raise ValueError("invalid exterior tag")
    if "boundary_layer" in config:
        from .layer_insertion import insert

        if "untangle" in config:
            raise ValueError("untangle the original core before insertion")
        return insert(p.astype(float), t.astype(np.int64), r.astype(np.int64),
                      dict(zip(map(tuple,k.tolist()),tags.tolist())), config["boundary_layer"],
                      config.get("insertion",{}), scale, fluid_components=count)
    if "insertion" in config:
        raise ValueError("insertion requires boundary_layer")
    p, t, r = p.astype(float)*scale, t.astype(np.int64), r.astype(np.int64)
    if "untangle" in config:
        from .untangle import untangle

        p, receipt = untangle(p, t, r, config["untangle"])
        if report is not None:
            report.update(receipt)
    return p, t, r, dict(zip(map(tuple,k.tolist()),tags.tolist()))
