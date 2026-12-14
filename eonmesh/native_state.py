"""Read-only v3 EONSim conforming elastic FSI checkpoint audit and neutral transfer.

The native solver's signature and reduced algebra are not regenerated here.
A native restart on the new mesh must be implemented by EONSim itself.
"""
from pathlib import Path
from contextlib import contextmanager
from tempfile import TemporaryDirectory
import math
import re
import numpy as np

from .bundle import _hash,_write_json
from .config import keys,number
from .partition import _load
from .prolong import lineage,_domain,_conservation

FORMAT="EONSim_checkpoint_v3"
POINT_BASE={"physical":10,"solid_displacement":3}
ALPHA={"fluid_rate":3,"mesh_velocity":3,"mesh_acceleration":3,"solid_acceleration":3}
BDF={"previous_physical":10,"previous_displacement":3}


def _file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or nonregular checkpoint/partition file "+str(path))
    return path


def generation(root):
    root=Path(root).resolve(strict=True)
    pointer=root/"current"
    if pointer.exists() or pointer.is_symlink():
        tokens=_file(pointer).read_text().split()
        if len(tokens)!=2 or tokens[0]!=FORMAT or not re.fullmatch(r"generation_[0-9]+",tokens[1]):
            raise ValueError("invalid native checkpoint current pointer")
        path=root/tokens[1]
        if path.is_symlink() or not path.is_dir():raise ValueError("invalid checkpoint generation")
        pointer_sha=_hash(pointer)
    else:path=root;pointer_sha=None
    manifest=_file(path/"manifest")
    words=manifest.read_text().split()
    if len(words)!=5 or words[0]!=FORMAT:raise ValueError("invalid v3 checkpoint manifest")
    ranks,step=int(words[1]),int(words[2]);time,dt=float(words[3]),float(words[4])
    if not 1<=ranks<=4096 or step<0 or not math.isfinite(time+dt) or time<0 or dt<=0:
        raise ValueError("invalid checkpoint rank count or clock")
    if {p.name for p in path.iterdir()}!={"manifest",*(f"state_rank{i}.h5" for i in range(ranks))}:
        raise ValueError("checkpoint generation file set differs")
    return path,{"ranks":ranks,"step":step,"time":time,"next_dt":dt,
                 "manifest_sha256":_hash(manifest),"current_sha256":pointer_sha}


def settings(config):
    keys(config,("scheme",),("rcr_count","coordinate_tolerance_m","state_tolerance"))
    scheme=config["scheme"]
    if scheme not in ("backward_euler","bdf2","generalized_alpha"):
        raise ValueError("unsupported FSI time scheme")
    n=config.get("rcr_count",0)
    if type(n) is not int or not 0<=n<=10000:raise ValueError("invalid RCR count")
    return {"scheme":scheme,"rcr_count":n,
            "coordinate_tolerance_m":number(config.get("coordinate_tolerance_m",1e-10),"coordinate_tolerance_m"),
            "state_tolerance":number(config.get("state_tolerance",1e-10),"state_tolerance")}


def _array(file,name,kind,size=None):
    import h5py
    obj=file[name]
    if (not isinstance(obj,(h5py.Dataset,np.ndarray)) or obj.ndim!=1 or obj.dtype.kind!=kind or
            (size is not None and len(obj)!=size)):
        raise ValueError("invalid native dataset "+name)
    if kind=="f" and obj.dtype.itemsize!=8:raise ValueError("native state requires float64 "+name)
    a=obj[:]
    if kind=="f" and not np.isfinite(a).all():raise ValueError("nonfinite native field "+name)
    return a


def _canonical(cells,regions):
    rows=np.column_stack((regions,np.sort(cells,axis=1)))
    return rows[np.lexsort(rows.T[::-1])]


def _check_exterior_faces(faces,tags,expected_faces,expected_tags):
    """Require the same physical exterior triangle/tag multiset.

    Local ordering and orientation may differ; missing, duplicate, internal
    or relabelled triangles must never enter an accepted source receipt.
    """
    if not np.array_equal(_canonical(faces,tags),_canonical(expected_faces,expected_tags)):
        raise ValueError("native source exterior faces/tags differ from EONMesh")


def _packed_audit(partition,ranks):
    packed=partition/"partition.h5"
    if packed.exists() or packed.is_symlink():
        from .packed_state import PackedAudit
        return PackedAudit(partition,ranks)
    return None


@contextmanager
def _partition_input(partition,rank,ranks,*,packed_audit=None):
    import h5py
    packed=partition/"partition.h5"
    if packed_audit is not None:
        if packed_audit.root!=partition or packed_audit.ranks!=ranks:
            raise ValueError("packed audit partition/ranks differ")
        yield _file(packed),packed_audit.read(rank)
    elif packed.exists() or packed.is_symlink():
        from .packed_state import rank_arrays
        # Same file identity across ranks; currently a serial reference
        # audit. No temporary rank-file expansion.
        yield _file(packed),rank_arrays(partition,rank,ranks)
    else:
        path=_file(partition/f"rank_{rank}.h5")
        with h5py.File(path,"r") as f:yield path,f


def _native_partition(partition,rank,ranks,*,packed_audit=None):
    with _partition_input(partition,rank,ranks,packed_audit=packed_audit) as (path,f):
        meta=_array(f,"meta","i",7)
        if (meta[0]!=2 or meta[1]!=rank or meta[2]!=ranks or meta[3]<0 or meta[4]<0
                or meta[5]<1 or meta[6]<1 or "reference_projection" in f or "general3d" in f):
            raise ValueError("native partition must be conforming Tet4 format 2")
        ids=_array(f,"node_ids","i");n=len(ids)
        coords=_array(f,"coordinates","f",3*n).reshape(-1,3)
        algebra=_array(f,"algebra_ids","i",n)
        owners=_array(f,"owners","i",n)
        cells=_array(f,"cell_ids","i")
        t=_array(f,"cell_nodes","i",4*len(cells)).reshape(-1,4)
        tags=_array(f,"cell_tags","i",len(cells))
        face_ids=_array(f,"face_ids","i")
        face_nodes=_array(f,"face_nodes","i",3*len(face_ids)).reshape(-1,3)
        face_tags=_array(f,"face_tags","i",len(face_ids))
        if "cell_offsets" in f and not np.array_equal(_array(f,"cell_offsets","i"),np.arange(0,4*len(cells)+1,4)):
            raise ValueError("native cell offsets are not Tet4")
    owned=int(meta[3]);begin=int(meta[4]);total=int(meta[5])
    if (not 0<=owned<=n or begin+owned>total or len(np.unique(ids))!=n
            or len(np.unique(algebra))!=n or np.any(algebra<0) or np.any(algebra>=total)
            or np.any(owners<0) or np.any(owners>=ranks)
            or not np.array_equal(owners[:owned],np.full(owned,rank))
            or not np.array_equal(algebra[:owned],np.arange(begin,begin+owned))
            or np.any(owners[owned:]==rank) or not np.isin(tags,[10,20]).all()
            or (len(t) and (t.min()<0 or t.max()>=n))
            or (len(face_nodes) and (face_nodes.min()<0 or face_nodes.max()>=n))):
        raise ValueError("invalid native node/cell ownership or connectivity")
    return {"path":path,"meta":meta,"ids":ids,"points":coords,"algebra":algebra,"owners":owners,
            "cell_ids":cells,"cells":t,"regions":tags,"faces":face_nodes,"face_tags":face_tags}


def _rcr_ports(value,count):
    """Explicit sorted physical tags and finite accepted reduced pressures."""
    q=np.asarray(value,dtype=float)
    if q.shape!=(2*count,) or not np.isfinite(q).all():
        raise ValueError("invalid RCR transfer port array")
    tags=q[::2]
    if np.any(tags<=0) or np.any(tags>np.iinfo(np.int32).max) or np.any(tags!=np.floor(tags)) or np.any(np.diff(tags)<=0):
        raise ValueError("invalid RCR transfer port tag order")
    return q


def _rcr_outlets(value,count,exterior_tags):
    """Bind explicitly exported circuit histories to existing mesh outlet tags.

    A pressure outlet need not have an RCR circuit; require a subset, not
    equality. EONMesh's conforming boundary convention reserves all other
    tags for the inlet, solid boundaries and the fluid/solid interface.
    """
    from .config import is_outlet
    ports=_rcr_ports(value,count)
    available={int(tag) for tag in exterior_tags if is_outlet(int(tag))}
    missing=sorted(set(map(int,ports[::2]))-available)
    if missing:
        raise ValueError("RCR transfer port absent from physical outlets: "+str(missing))
    return ports


def _checkpoint(path,part,clock,config):
    import h5py
    rank=int(part["meta"][1]);n=len(part["ids"]);file=_file(path/f"state_rank{rank}.h5")
    shapes=dict(POINT_BASE);global_sizes={"rigid":2}
    if config["rcr_count"]:global_sizes["rcr_capacitor"]=3*config["rcr_count"]
    if config["scheme"]=="generalized_alpha":
        shapes.update(ALPHA);global_sizes["time_metadata"]=2
    elif config["scheme"]=="bdf2":
        shapes.update(BDF);global_sizes.update(previous_rigid=2,time_metadata=1)
    with h5py.File(file,"r") as f:
        if "transfer_physics_signature" in f:
            global_sizes["transfer_physics_signature"]=2
            if config["rcr_count"]:global_sizes["transfer_rcr_ports"]=2*config["rcr_count"]
        if set(f.keys())!={"metadata","clock","reduced",*shapes,*global_sizes}:
            raise ValueError("native checkpoint field set differs from requested elastic FSI scheme")
        meta=_array(f,"metadata","u",9)
        if (meta[0]!=3 or not np.array_equal(meta[1:7],part["meta"][1:7])
                or int(meta[8])!=clock["step"]):
            raise ValueError("checkpoint metadata differs from native partition")
        if not np.array_equal(_array(f,"clock","f",2),[clock["time"],clock["next_dt"]]):
            raise ValueError("checkpoint clock differs from manifest")
        reduced=_array(f,"reduced","f")
        if not len(reduced):raise ValueError("empty reduced state")
        values={key:_array(f,key,"f",n*width).reshape(n,width) for key,width in shapes.items()}
        globals_={key:_array(f,key,"f",count) for key,count in global_sizes.items()}
    if "transfer_rcr_ports" in globals_:
        _rcr_ports(globals_["transfer_rcr_ports"],config["rcr_count"])
    if "transfer_physics_signature" in globals_:
        token=globals_["transfer_physics_signature"]
        if np.any(token<0) or np.any(token>2**32-1) or np.any(token!=np.floor(token)):
            raise ValueError("invalid transfer physics identity limbs")
    if config["scheme"]=="generalized_alpha" and globals_["time_metadata"][0] not in (0,1):
        raise ValueError("invalid generalized-alpha ready flag")
    if config["scheme"]=="bdf2" and not 0<=globals_["time_metadata"][0]<=clock["time"]:
        raise ValueError("invalid BDF2 previous time step")
    return values,globals_,{"file":file.name,"sha256":_hash(file),"signature":str(int(meta[7])),
                           "reduced_size":len(reduced),"local_nodes":n,"owned_nodes":int(meta[3])}


def read(source,partition,checkpoint,config):
    """Audit a conforming native partition and checkpoint against an EONMesh bundle.

    This serial reference importer intentionally limits source size. Match native
    coordinates bijectively and compare all owned cell/region tuples and physical
    exterior face/tag tuples; preserve
    ghost consistency and global history. Native signature is recorded, not
    recomputed (physical parameters and reduced algebra belong to EONSim).
    """
    from scipy.spatial import cKDTree
    cfg=settings(config);source=Path(source);partition=Path(partition).resolve(strict=True)
    root=Path(checkpoint).resolve(strict=True)
    gen,clock=generation(root);ranks=clock["ranks"]
    old=_load(source);p,t,r,a,tags,anatomy=old
    if set(r)!={10,20} or anatomy is not None or len(t)>1000000:
        raise ValueError("reference native state importer requires pure elastic FSI Tet4 <= 1M cells")
    manifest=_file(partition/"manifest.yaml")
    expected={"version":1,"ranks":ranks,"global_nodes":len(p),"global_cells":len(t)}
    data={}
    for line in manifest.read_text().splitlines():
        k,v=line.split(":",1)
        if k in data:raise ValueError("duplicate native partition manifest key")
        data[k]=int(v)
    if data!=expected:raise ValueError("native partition manifest differs from EONMesh")
    partition_manifest_sha=_hash(manifest)
    identity=_hash(source/"manifest.json")
    tree=cKDTree(p);parts=[];states=[];rows=[];all_cells=[];all_regions=[]
    all_faces=[];all_face_tags=[]
    ownership=np.full(len(p),-1,dtype=np.int64);algebra_by_node=np.full(len(p),-1,dtype=np.int64)
    native_ids=np.empty(len(p),dtype=np.int64);globals_=None;fields=None;prefix=0
    packed_audit=_packed_audit(partition,ranks)
    for rank in range(ranks):
        part=_native_partition(partition,rank,ranks,packed_audit=packed_audit)
        phash=packed_audit.sha256 if packed_audit is not None else _hash(part["path"])
        meta=part["meta"]
        if int(meta[4])!=prefix or int(meta[5])!=len(p) or int(meta[6])!=len(t):
            raise ValueError("native global counts or ownership prefix differ")
        dist,match=tree.query(part["points"],p=np.inf)
        if (np.any(dist>cfg["coordinate_tolerance_m"]) or len(np.unique(match))!=len(match)
                or np.any(tree.query(part["points"],k=2,p=np.inf)[0][:,1]<=cfg["coordinate_tolerance_m"])):
            raise ValueError("native node coordinates do not match EONMesh bijectively")
        part["match"]=match;own=int(meta[3]);prefix+=own;ids=match[:own]
        if np.any(ownership[ids]!=-1):raise ValueError("duplicate owned source nodes")
        ownership[ids]=rank;algebra_by_node[ids]=part["algebra"][:own];native_ids[ids]=part["ids"][:own]
        values,global_values,receipt=_checkpoint(gen,part,clock,cfg)
        if fields is None:
            fields={k:np.empty((len(p),v.shape[1])) for k,v in values.items()}
            globals_=global_values
        else:
            if set(globals_)!=set(global_values) or any(not np.allclose(globals_[k],v,rtol=cfg["state_tolerance"],atol=cfg["state_tolerance"])
                   for k,v in global_values.items()):
                raise ValueError("global checkpoint history differs across ranks")
            if "transfer_physics_signature" in global_values and not np.array_equal(global_values["transfer_physics_signature"],globals_["transfer_physics_signature"]):
                raise ValueError("transfer physics identities differ across ranks")
            for key in ("rcr_capacitor","transfer_rcr_ports"):
                if key in global_values and not np.array_equal(global_values[key],globals_[key]):
                    raise ValueError("RCR global checkpoint history differs across ranks: "+key)
            if "time_metadata" in global_values and global_values["time_metadata"][0]!=globals_["time_metadata"][0]:
                raise ValueError("integration readiness/history differs across ranks")
        for k,v in values.items():fields[k][ids]=v[:own]
        all_cells.append(match[part["cells"]]);all_regions.append(part["regions"])
        all_faces.append(match[part["faces"]]);all_face_tags.append(part["face_tags"])
        rows.append({**receipt,"rank":rank,"partition_sha256":phash})
        parts.append(part);states.append(values)
    if prefix!=len(p) or np.any(ownership<0) or len(np.unique(native_ids))!=len(p):
        raise ValueError("incomplete native global ownership")
    if not np.array_equal(_canonical(np.vstack(all_cells),np.concatenate(all_regions)),_canonical(t,r)):
        raise ValueError("native owned Tet4 topology differs from EONMesh")
    outside=a.neighbors<0
    _check_exterior_faces(np.vstack(all_faces),np.concatenate(all_face_tags),
                          a.faces[outside],tags[outside])
    if "transfer_rcr_ports" in globals_:
        _rcr_outlets(globals_["transfer_rcr_ports"],cfg["rcr_count"],
                     tags[outside & (r[a.owners]==10)])
    worst=0.
    for part,values,receipt in zip(parts,states,rows):
        match=part["match"]
        if (not np.array_equal(ownership[match],part["owners"]) or
                not np.array_equal(algebra_by_node[match],part["algebra"]) or
                not np.array_equal(native_ids[match],part["ids"])):
            raise ValueError("native ghost node identity differs from owner")
        for k,v in values.items():
            expected=fields[k][match];difference=float(np.max(np.abs(expected-v)))
            worst=max(worst,difference)
            if not np.allclose(expected,v,rtol=cfg["state_tolerance"],atol=cfg["state_tolerance"]):
                raise ValueError("native ghost checkpoint field differs from owner: "+k)
        if ((packed_audit is None and _hash(part["path"])!=receipt["partition_sha256"])
                or _hash(gen/receipt["file"])!=receipt["sha256"]):
            raise ValueError("native files changed during audit")
    if packed_audit is not None:packed_audit.verify()
    if identity!=_hash(source/"manifest.json") or partition_manifest_sha!=_hash(manifest) or generation(root)!=(gen,clock):
        raise ValueError("native source, partition or checkpoint changed")
    receipt={"format":1,"schema":"eonmesh.native-fsi-state-audit","source_manifest_sha256":identity,
             "partition_manifest_sha256":partition_manifest_sha,"checkpoint":clock,"settings":cfg,
             "ranks":rows,"max_ghost_absolute_error":worst,"source_points":len(p),"source_cells":len(t),
             "global_state":{k:v.tolist() for k,v in globals_.items()},
             "scope":"read-only metadata, nodal and cell identity audit; native signature/reduced consistency not certified"}
    return old,fields,receipt


def audit(source,partition,checkpoint,config):
    return read(source,partition,checkpoint,config)[2]


def _prolong_fields(points,cells,regions,old_count,edges,fields):
    """Prolong active FE fields only; canonical zero for new inactive slots.

    A fluid-only edge may touch a shared node with nonzero solid velocity;
    similarly a solid-only edge can touch a shared node carrying pressure.
    Such inactive extension slots are not FE functions on that material.
    Never change original nodes or active interpolants, including all
    shared interface components and the algorithmic time histories.
    """
    nf=len(points)
    if set(edges)!=set(range(old_count,nf)):raise ValueError("incomplete midpoint identities")
    fluid=np.zeros(nf,dtype=bool);solid=np.zeros(nf,dtype=bool)
    fluid[np.unique(cells[regions==10])]=True
    solid[np.unique(cells[regions==20])]=True
    new=np.arange(nf)>=old_count
    result={};inactive={}
    for k,v in fields.items():
        w=np.empty((nf,v.shape[1]));w[:old_count]=v
        for mid,(i,j) in edges.items():
            if not 0<=i<old_count or not 0<=j<old_count:raise ValueError("invalid midpoint parent")
            w[mid]=.5*v[i]+.5*v[j]
        masks=[]
        if k in ("physical","previous_physical"):
            masks=[(new&~fluid,slice(0,7)),(new&~solid,slice(7,10))]
        elif k in ("solid_displacement","previous_displacement","solid_acceleration"):
            masks=[(new&~solid,slice(None))]
        elif k in ("fluid_rate","mesh_velocity","mesh_acceleration"):
            masks=[(new&~fluid,slice(None))]
        else:raise ValueError("unknown neutral nodal field "+k)
        changed=0;maximum=0.
        for mask,slot in masks:
            a=w[mask,slot]
            changed+=int(np.count_nonzero(a))
            if a.size:maximum=max(maximum,float(np.max(np.abs(a))))
            w[mask,slot]=0.
        if not np.isfinite(w).all():raise ValueError("nonfinite prolonged state")
        result[k]=w;inactive[k]={"zeroed_nonzero_components":changed,"max_removed_absolute":maximum}
    return result,inactive


def transfer(source,derived,partition,checkpoint,config,destination):
    """Neutral target reference state, never a native solver restart file."""
    source=Path(source);derived=Path(derived);dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    old,fields,receipt=read(source,partition,checkpoint,config)
    original,new,edges,parents=lineage(source,derived)
    if receipt["source_manifest_sha256"]!=_hash(source/"manifest.json"):
        raise ValueError("source changed during state transfer")
    p,t,r,a,tags,_=old;q,c,s,b,btags,_=new
    result,inactive=_prolong_fields(q,c,s,len(p),edges,fields)
    # Check the active fluid/solid fields in their respective domains.
    reports={}
    for name in ("fluid","solid"):
        x,u,ids,ci=_domain(old,name);y,v,jds,ji=_domain(new,name)
        active={"physical":slice(0,7)} if name=="fluid" else {"physical":slice(7,10),"solid_displacement":slice(None)}
        if "previous_physical" in fields:
            active["previous_physical"]=active["physical"]
            if name=="solid":active["previous_displacement"]=slice(None)
        if "fluid_rate" in fields:
            if name=="fluid":active.update({k:slice(None) for k in ("fluid_rate","mesh_velocity","mesh_acceleration")})
            else:active["solid_acceleration"]=slice(None)
        reports[name]={k:_conservation(fields[k][ids,slot],result[k][jds,slot],u,v,
                             a.volumes[ci],b.volumes[ji],True) for k,slot in active.items()}
    identity=_hash(derived/"transform.json");target=_hash(derived/"mesh"/"manifest.json")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-native-state-") as tmp:
        stage=Path(tmp)/"state";stage.mkdir()
        path=stage/"reference-state.npz"
        np.savez_compressed(path,format=np.array(1),points=q,cells=c,regions=s,**result)
        with np.load(path,allow_pickle=False) as f:
            expected={"format":np.array(1),"points":q,"cells":c,"regions":s,**result}
            if set(f.files)!=set(expected) or any(not np.array_equal(f[k],v) for k,v in expected.items()):
                raise ValueError("neutral state readback mismatch")
        report={"format":1,"schema":"eonmesh.neutral-fsi-state","source":receipt,
                "target_manifest_sha256":target,"transform_sha256":identity,
                "target_points":len(q),"target_cells":len(c),"integrals":reports,"inactive_new_slots":inactive,
                "state_sha256":_hash(path),"native_restart_compatible":False,
                "scope":"nested reference physical/history state only; EONSim must reconstruct reduced layout and signature"}
        _write_json(stage/"state.json",report)
        if identity!=_hash(derived/"transform.json") or target!=_hash(derived/"mesh"/"manifest.json"):
            raise ValueError("derived mesh changed during state transfer")
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return report
