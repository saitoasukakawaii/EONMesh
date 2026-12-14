"""Neutral HDF5 import package for the EONSim target native partition.

This never manufactures a native checkpoint signature or reduced vector.
Only a source checkpoint carrying the opt-in solver-exported physics
identity is eligible. The target solver independently checks that identity.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .bundle import _hash,_write_json
from .config import load_json
from .partition import _load
from .native_state import _native_partition,_packed_audit,_canonical,settings,POINT_BASE,ALPHA,BDF

SCHEMA="EONMesh_fsi_transfer_v1"


def _parts(target,partition,tolerance):
    from scipy.spatial import cKDTree
    p,t,r,a,tags,anatomy=_load(target)
    if set(r)!={10,20} or anatomy is not None or len(t)>1000000:
        raise ValueError("target requires pure conforming elastic Tet4 <=1M cells")
    path=partition/"manifest.yaml"
    if path.is_symlink():raise ValueError("nonregular native partition manifest")
    manifest={}
    for line in path.read_text().splitlines():
        k,v=line.split(":",1)
        if k in manifest:raise ValueError("duplicate native partition manifest key")
        manifest[k]=int(v)
    ranks=manifest.get("ranks",0)
    if not 1<=ranks<=4096 or manifest!={"version":1,"ranks":ranks,"global_nodes":len(p),"global_cells":len(t)}:
        raise ValueError("target native partition manifest differs from target mesh")
    digest=_hash(path)
    tree=cKDTree(p);parts=[];cells=[];regions=[];faces=[];face_tags=[];prefix=0
    owner=np.full(len(p),-1,dtype=np.int64)
    ids=np.empty(len(p),dtype=np.int64);algebra=np.empty(len(p),dtype=np.int64)
    packed_audit=_packed_audit(partition,ranks)
    for rank in range(ranks):
        part=_native_partition(partition,rank,ranks,packed_audit=packed_audit)
        part["sha256"]=packed_audit.sha256 if packed_audit is not None else _hash(part["path"])
        if packed_audit is not None:
            part["packed_receipt_sha256"]=packed_audit.receipt_sha256
        m=part["meta"];n=int(m[3])
        if int(m[4])!=prefix or int(m[5])!=len(p) or int(m[6])!=len(t):
            raise ValueError("target native ownership prefix/count differs")
        prefix+=n
        distances,match=tree.query(part["points"],p=np.inf)
        if (np.any(distances>tolerance) or len(np.unique(match))!=len(match)
                or np.any(tree.query(part["points"],p=np.inf,k=2)[0][:,1]<=tolerance)):
            raise ValueError("target native coordinate match is not bijective")
        owned=match[:n]
        if np.any(owner[owned]>=0):raise ValueError("duplicate target node owners")
        owner[owned]=rank;ids[owned]=part["ids"][:n];algebra[owned]=part["algebra"][:n]
        cells.append(match[part["cells"]]);regions.append(part["regions"])
        faces.append(match[part["faces"]]);face_tags.append(part["face_tags"])
        part["match"]=match;parts.append(part)
    if prefix!=len(p) or np.any(owner<0) or len(np.unique(ids))!=len(p):
        raise ValueError("incomplete target native ownership")
    if not np.array_equal(_canonical(np.vstack(cells),np.concatenate(regions)),_canonical(t,r)):
        raise ValueError("target native owned cells differ")
    outside=a.neighbors<0
    if not np.array_equal(_canonical(np.vstack(faces),np.concatenate(face_tags)),
                          _canonical(a.faces[outside],tags[outside])):
        raise ValueError("target native exterior faces/tags differ")
    for part in parts:
        m=part["match"]
        if (not np.array_equal(owner[m],part["owners"]) or not np.array_equal(ids[m],part["ids"])
                or not np.array_equal(algebra[m],part["algebra"])):
            raise ValueError("target native ghost identities differ")
    if packed_audit is not None:packed_audit.verify()
    return p,t,r,parts,digest


def _verify_partition_files(partition,parts):
    """Recheck every distinct native input file once before publication."""
    expected={}
    for part in parts:
        candidates=[(part["path"],part["sha256"])]
        if "packed_receipt_sha256" in part:
            candidates.append((partition/"packed.json",part["packed_receipt_sha256"]))
        for path,digest in candidates:
            if expected.setdefault(path,digest)!=digest:
                raise ValueError("inconsistent native partition identity")
    for path,digest in expected.items():
        if path.is_symlink() or not path.is_file() or _hash(path)!=digest:
            raise ValueError("target native partition changed")
    if partition/"partition.h5" in expected and any(partition.glob("rank_*.h5")):
        raise ValueError("ambiguous packed/legacy native partition")


def pack(target,neutral,target_partition,destination):
    import h5py
    target=Path(target).resolve(strict=True);neutral=Path(neutral).resolve(strict=True)
    partition=Path(target_partition).resolve(strict=True);dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    receipt=load_json(neutral/"state.json")
    target_hash=_hash(target/"manifest.json")
    source=receipt["source"];state=neutral/"reference-state.npz"
    receipt_hash=_hash(neutral/"state.json")
    if (receipt.get("schema")!="eonmesh.neutral-fsi-state" or receipt.get("native_restart_compatible") is not False
            or receipt["target_manifest_sha256"]!=target_hash or receipt["state_sha256"]!=_hash(state)):
        raise ValueError("neutral state identity differs from target")
    cfg=settings(source["settings"])
    glob=source["global_state"]
    token=np.asarray(glob.get("transfer_physics_signature",[]))
    if (token.shape!=(2,) or not np.isfinite(token).all() or np.any(token!=np.floor(token))
            or np.any(token<0) or np.any(token>2**32-1)):
        raise ValueError("source requires native -fsi_transfer_export physics identity")
    physics=(int(token[0])<<32)|int(token[1])
    fields=dict(POINT_BASE);global_shapes={"rigid":2}
    if cfg["rcr_count"]:
        from .native_state import _rcr_ports
        _rcr_ports(glob.get("transfer_rcr_ports",[]),cfg["rcr_count"])
        global_shapes["rcr_capacitor"]=3*cfg["rcr_count"]
        global_shapes["transfer_rcr_ports"]=2*cfg["rcr_count"]
    if cfg["scheme"]=="generalized_alpha":
        fields.update(ALPHA);global_shapes["time_metadata"]=2
    elif cfg["scheme"]=="bdf2":
        fields.update(BDF);global_shapes.update(previous_rigid=2,time_metadata=1)
    if set(glob)!=set(global_shapes)|{"transfer_physics_signature"}:
        raise ValueError("unexpected global transfer field schema")
    globals_={k:np.asarray(glob[k],dtype=np.float64) for k in global_shapes}
    if any(v.shape!=(global_shapes[k],) or not np.isfinite(v).all() for k,v in globals_.items()):
        raise ValueError("invalid global transfer field")
    clock=source["checkpoint"];step=clock["step"];time=clock["time"];dt=clock["next_dt"]
    if (type(step) is not int or step<=0 or not np.isfinite(time+dt) or time<=0 or dt<=0):
        raise ValueError("invalid accepted transfer clock")
    if cfg["scheme"]=="generalized_alpha" and globals_["time_metadata"][0]!=1:
        raise ValueError("transfer requires ready generalized-alpha history")
    if cfg["scheme"]=="bdf2" and not 0<globals_["time_metadata"][0]<=time:
        raise ValueError("transfer requires ordinary BDF2 history")
    p,t,r,parts,partition_hash=_parts(target,partition,cfg["coordinate_tolerance_m"])
    if cfg["rcr_count"]:
        from .native_state import _rcr_outlets
        _rcr_outlets(globals_["transfer_rcr_ports"],cfg["rcr_count"],
                     np.concatenate([part["face_tags"] for part in parts]))
    with np.load(state,allow_pickle=False) as f:
        if set(f.files)!={"format","points","cells","regions",*fields} or f["format"].item()!=1:
            raise ValueError("invalid neutral nodal schema")
        if not all(np.array_equal(f[k],a) for k,a in (("points",p),("cells",t),("regions",r))):
            raise ValueError("neutral geometry differs from target")
        values={k:f[k] for k in fields}
    if any(v.dtype.kind!="f" or v.shape!=(len(p),fields[k]) or not np.isfinite(v).all() for k,v in values.items()):
        raise ValueError("invalid neutral nodal fields")
    dest.parent.mkdir(parents=True,exist_ok=True)
    ranks=len(parts)
    with TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-restart-") as tmp:
        stage=Path(tmp)/"transfer";stage.mkdir();rows=[]
        for rank,part in enumerate(parts):
            m=part["meta"];indices=part["match"]
            arrays={"metadata":np.array([1,*map(int,m[1:7]),physics,step],dtype=np.uint64),
                    "clock":np.array([time,dt],dtype=np.float64),
                    "node_ids":part["ids"],"coordinates":part["points"],
                    "algebra_ids":part["algebra"],"owners":part["owners"],
                    "cell_ids":part["cell_ids"],"cell_nodes":part["cells"],"cell_tags":part["regions"],
                    "face_nodes":part["faces"],"face_tags":part["face_tags"]}
            arrays.update({k:v[indices] for k,v in values.items()});arrays.update(globals_)
            name=f"transfer_rank{rank}.h5";file=stage/name
            with h5py.File(file,"x") as out:
                for k,v in arrays.items():out.create_dataset(k,data=np.asarray(v).ravel())
            with h5py.File(file,"r") as f:
                if set(f.keys())!=set(arrays) or any(not np.array_equal(f[k][:],np.asarray(v).ravel()) for k,v in arrays.items()):
                    raise ValueError("transfer HDF5 readback differs")
            rows.append({"rank":rank,"file":name,"sha256":_hash(file),"partition_sha256":part["sha256"],
                         "local_nodes":len(indices),"owned_nodes":int(m[3])})
        (stage/"manifest").write_text(f"{SCHEMA} {ranks} {step} {time:.17g} {dt:.17g} {physics}\n")
        report={"format":1,"schema":SCHEMA,"source":source,"target_manifest_sha256":target_hash,
                "neutral_state_sha256":receipt["state_sha256"],"neutral_receipt_sha256":receipt_hash,
                "target_partition_manifest_sha256":partition_hash,"physics_signature":str(physics),
                "scheme":cfg["scheme"],"step":step,"time":time,"next_dt":dt,
                "ranks":rows,"manifest_sha256":_hash(stage/"manifest"),
                "native_restart_compatible":False,"requires_solver_import":True}
        _write_json(stage/"transfer.json",report)
        _verify_partition_files(partition,parts)
        if (_hash(target/"manifest.json")!=target_hash or _hash(neutral/"state.json")!=receipt_hash
                or _hash(state)!=receipt["state_sha256"] or _hash(partition/"manifest.yaml")!=partition_hash):
            raise ValueError("transfer inputs changed")
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return report
