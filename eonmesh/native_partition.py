"""Build native EONSim Tet4 rank arrays from distributed HDF5.

Collectively write a single packed HDF5 file, with a native manifest.
The solver reads its rank slice independently. No METIS re-partition,
global mesh gather, forged checkpoint, or new physics state is involved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import _hash,_write_json
from .config import load_json
from .distributed import phase,exchange,_route,_groups,_faces,_nodes,_global_ids
from .parallel_hdf5 import _h5,_io,_offsets,GROUPS
from .quality import _metrics,_OUTWARD

I64=np.dtype("<i8")
I32=np.dtype("<i4")
F64=np.dtype("<f8")
U64=np.dtype("<u8")


def _equal(a,b,message="distributed input differs"):
    if not np.array_equal(a,b):raise ValueError(message)


def _input(comm,root):
    root=Path(root)
    def receipt():
        candidates=[root/k for k in ("distributed.json","refinement.json","rebalance.json") if (root/k).is_file()]
        if len(candidates)!=1:raise ValueError("expected one published distributed mesh receipt")
        file=candidates[0];rec=load_json(file)
        if rec["parts"]!=comm.size or rec["driver"]!="mpio" or rec["has_anatomy"]:
            raise ValueError("packed native v1 requires pure Tet4 and matching communicator")
        if comm.rank==0 and _hash(root/"mesh.h5")!=rec["hdf5_sha256"]:
            raise ValueError("distributed mesh checksum mismatch")
        return rec,_hash(file)
    meta,receipt_hash=phase(comm,receipt)
    if len(set(comm.allgather(receipt_hash)))!=1:raise ValueError("ranks read different mesh receipts")
    h5=_h5(comm);a={}
    shapes={"coordinates":(3,),"cells":(4,),"adjacency":(4,3),"physical_faces":(9,)}
    with h5.File(root/"mesh.h5","r",driver="mpio",comm=comm) as f:
        def header():
            if (f.attrs["schema"]!="eonmesh.distributed-tet4" or f.attrs["version"]!=1 or
                f.attrs["parts"]!=comm.size or f.attrs["source_partition_sha256"]!=meta["source_partition_sha256"]):
                raise ValueError("distributed HDF5 schema mismatch")
        phase(comm,header)
        for group,names in GROUPS.items():
            off=_offsets(meta,group)
            phase(comm,lambda:_equal(f["rank_offsets"][group][:],off,"rank offsets differ"))
            n=int(off[comm.rank+1]-off[comm.rank])
            for name in names:
                d=f[group][name];tail=shapes.get(name,())
                dtype=F64 if name=="coordinates" else I64
                def validate():
                    if d.shape!=(int(off[-1]),)+tail or d.dtype!=dtype:
                        raise ValueError("distributed dataset extent or type differs")
                phase(comm,validate)
                a[name]=_io(h5,d,int(off[comm.rank]),np.empty((n,)+tail,dtype=dtype),False)
    return a,meta,receipt_hash


def _nodal_directory(comm,a,meta):
    """Return coordinates, ownership and algebra IDs for local owned cells."""
    off=_offsets(meta,"nodes")
    ids=a["node_ids"];xyz=a["coordinates"]
    def validate():
        if (np.any(ids<=0) or np.any(ids[1:]<=ids[:-1]) or not np.isfinite(xyz).all()
                or not len(a["cells"]) or np.any(a["cells"]<=0) or np.any(a["anatomy"])
                or not np.isin(a["regions"],[10,20]).all()):
            raise ValueError("invalid owned native input")
    phase(comm,validate)
    algebra=np.arange(off[comm.rank],off[comm.rank+1],dtype=np.int64)
    # Directory carries full 64-bit global identity. Coordinate bits are
    # transported losslessly, not converted to integer-valued coordinates.
    records=np.column_stack((ids,np.full(len(ids),comm.rank),algebra,np.ascontiguousarray(xyz).view(np.int64)))
    directory=exchange(comm,records,_route(ids,comm.size))
    needed=np.unique(a["cells"])
    requests=np.column_stack((needed,np.full(len(needed),comm.rank)))
    incoming=exchange(comm,requests,_route(needed,comm.size))
    def respond():
        d=directory[np.argsort(directory[:,0])]
        if len(np.unique(d[:,0]))!=len(d):raise ValueError("duplicate owned node")
        pos=np.searchsorted(d[:,0],incoming[:,0])
        if np.any(pos>=len(d)) or not np.array_equal(d[pos,0],incoming[:,0]):
            raise ValueError("cell references missing global node")
        return np.column_stack((incoming[:,1],d[pos]))
    reply=phase(comm,respond);got=exchange(comm,reply,reply[:,0])
    def local():
        q=got[np.argsort(got[:,1])]
        _equal(q[:,1],needed,"incomplete native node lookup")
        return q[:,1],q[:,2],q[:,3],np.ascontiguousarray(q[:,4:]).view(np.float64)
    return phase(comm,local)


def _tags(comm,needed,cells,regions,faces):
    """Complete global incidence tags on *every* local vertex, including ghosts."""
    # No material interface is an exterior face in EONSim's joined conforming
    # partition. Interface membership follows the two incident region tags.
    ext=faces[faces[:,7]==0]
    region=np.column_stack((cells.ravel(),np.ones(cells.size,dtype=np.int64),np.repeat(regions,4)))
    boundary=np.column_stack((ext[:,1:4].ravel(),np.zeros(3*len(ext),dtype=np.int64),np.repeat(ext[:,4],3)))
    row=np.unique(np.vstack((region,boundary)),axis=0)
    directory=exchange(comm,row,_route(row[:,0],comm.size))
    req=exchange(comm,np.column_stack((needed,np.full(len(needed),comm.rank))),_route(needed,comm.size))
    def respond():
        directory_sorted,starts,count=_groups(np.unique(directory,axis=0),1)
        table={int(directory_sorted[i,0]):directory_sorted[i:i+n] for i,n in zip(starts,count)}
        reply=[]
        for node,rank in req:
            if int(node) not in table:raise ValueError("node has no cell region")
            values=table[int(node)]
            reply.append(np.column_stack((np.full(len(values),rank),values)))
        return np.vstack(reply) if reply else np.empty((0,4),dtype=np.int64)
    reply=phase(comm,respond);got=exchange(comm,reply,reply[:,0])
    def local():
        result={}
        for kind,key in ((0,"boundary"),(1,"region")):
            rows=np.unique(got[got[:,2]==kind][:,[1,3]],axis=0)
            lookup={int(node):[] for node in needed}
            for node,value in rows:lookup[int(node)].append(int(value))
            if kind==1 and any(not v for v in lookup.values()):raise ValueError("missing region incidence")
            result[key]=lookup
        return result
    return phase(comm,local)


def _csr(ordered,rows):
    ptr=[0];values=[]
    for node in ordered:
        q=sorted(set(rows[int(node)]));values.extend(q);ptr.append(len(values))
    return np.array(ptr,dtype=I64),np.array(values,dtype=I32)


def _adjacency(comm,local_cells,algebra,owners,owned_ids):
    """All cell-induced row/column pairs sent to the native row owner."""
    row=np.repeat(algebra[local_cells],4,axis=1).ravel()
    col=np.tile(algebra[local_cells],(1,4)).ravel()
    route=np.repeat(owners[local_cells],4,axis=1).ravel()
    q=np.unique(np.column_stack((row,col,route)),axis=0)
    got=exchange(comm,q[:,:2],q[:,2])
    def local():
        pairs=np.unique(got,axis=0);rows={int(i):[] for i in owned_ids}
        for i,j in pairs:
            if int(i) not in rows:raise ValueError("adjacency routed to non-owner")
            rows[int(i)].append(int(j))
        ptr=[0];columns=[]
        for i in owned_ids:
            values=rows[int(i)]
            if int(i) not in values:raise ValueError("owned row lacks diagonal")
            columns.extend(values);ptr.append(len(columns))
        return np.array(ptr,dtype=I64),np.array(columns,dtype=I64)
    return phase(comm,local)


def _validate_physical(d,adj,faces):
    t=d["cells"];r=d["regions"];cid=d["cell_ids"]
    f=t[:,_OUTWARD].reshape(-1,3);n=adj.reshape(-1,3);region=np.repeat(r,4);owner=np.repeat(cid,4)
    mask=(n[:,0]==0)|((n[:,0]>0)&(region<n[:,2]))
    expected={tuple(sorted(x)):(tuple(x),int(i),int(j[0]),int(k))
              for x,i,j,k in zip(f[mask],owner[mask],n[mask],region[mask])}
    def winding(x):
        a,b,c=x;return (a>b)^(b>c)^(a>c)
    for row in faces:
        fid,x,y,z,tag,other,i,j,k=map(int,row)
        key=tuple(sorted((x,y,z)))
        if key not in expected:raise ValueError("unexpected physical face")
        v,owner,neighbor,region=expected.pop(key)
        if (i,j,k)!=(owner,neighbor,region) or winding(v)!=winding((x,y,z)):
            raise ValueError("physical face incidence or orientation differs")
        if j and (k!=10 or tag!=3 or other!=13):raise ValueError("invalid material interface tags")
        if not j and (other!=0 or not (tag in (1,2,3) or tag>=100 if k==10 else tag in (11,12,14))):
            raise ValueError("invalid exterior tags")
    if expected:raise ValueError("missing physical face")


def construct(comm,source):
    from mpi4py import MPI
    a,meta,receipt_hash=_input(comm,source)
    ids,owner,algebra,points=_nodal_directory(comm,a,meta)
    d={"own":np.arange(len(a["cell_ids"])),"cell_ids":a["cell_ids"],"cells":a["cells"],
       "regions":a["regions"],"anatomy":a["anatomy"],"node_ids":ids,
       "points":points,"node_ranks":owner,"node_incident":np.ones(len(ids),dtype=np.int64)}
    def geometry():
        _metrics(points,np.searchsorted(ids,a["cells"]))
        _validate_physical(d,a["adjacency"],a["physical_faces"])
    phase(comm,geometry)
    nodes=_nodes(comm,d)
    phase(comm,lambda:_equal(nodes["node_ids"],a["node_ids"],"owned nodes differ"))
    phase(comm,lambda:_equal(nodes["coordinates"],a["coordinates"],"owned coordinates differ"))
    adj,cut,_=_faces(comm,d)
    phase(comm,lambda:_equal(adj,a["adjacency"],"face adjacency differs"))
    flat=adj.reshape(-1,3)
    ghosts=np.unique(flat[(flat[:,1]>=0)&(flat[:,1]!=comm.rank),:2],axis=0)
    phase(comm,lambda:_equal(ghosts,np.column_stack((a["ghost_ids"],a["ghost_ranks"])),"ghost adjacency differs"))
    if (int(comm.allreduce(cut,op=MPI.SUM))!=meta["cut_faces"] or
            _global_ids(comm,a["node_ids"])!=meta["global_nodes"] or
            _global_ids(comm,a["cell_ids"])!=meta["global_cells"] or
            _global_ids(comm,a["physical_faces"][:,0])!=meta["global_physical_faces"]):
        raise ValueError("native input global counts differ")
    tags=_tags(comm,ids,a["cells"],a["regions"],a["physical_faces"])
    order=np.lexsort((ids,owner!=comm.rank))
    inverse=np.empty(len(order),dtype=np.int64);inverse[order]=np.arange(len(order))
    local=inverse[np.searchsorted(ids,a["cells"])]
    ni=ids[order];nr=owner[order];alg=algebra[order];xyz=points[order]
    owned=len(a["node_ids"]);off=_offsets(meta,"nodes")
    def numbering():
        if (len(ni)>np.iinfo(np.int32).max or 4*len(local)>np.iinfo(np.int32).max or
                np.any(nr[:owned]!=comm.rank) or np.any(nr[owned:]==comm.rank)):
            raise ValueError("native local indices or ownership invalid")
        _equal(alg[:owned],np.arange(off[comm.rank],off[comm.rank+1]),"native owned algebra prefix differs")
    phase(comm,numbering)
    rp,rc=_adjacency(comm,local,alg,nr,alg[:owned])
    bp,bt=_csr(ni,tags["boundary"]);cp,ct=_csr(ni,tags["region"])
    faces=a["physical_faces"];ext=faces[faces[:,7]==0]
    arrays={"meta":np.array([2,comm.rank,comm.size,owned,off[comm.rank],meta["global_nodes"],meta["global_cells"]],dtype=I64),
            "topological_dimension":np.array([3],dtype=I32),
            "node_ids":ni.astype(I64),"coordinates":xyz.astype(F64).ravel(),
            "algebra_ids":alg.astype(I64),"owners":nr.astype(I32),
            "cell_ids":a["cell_ids"].astype(I64),"cell_nodes":local.astype(I32).ravel(),
            "cell_offsets":np.arange(0,4*len(local)+1,4,dtype=I32),"cell_tags":a["regions"].astype(I32),
            "face_ids":ext[:,0].astype(I64),"face_nodes":inverse[np.searchsorted(ids,ext[:,1:4])].astype(I32).ravel(),
            "face_tags":ext[:,4].astype(I32),
            "boundary_offsets":bp,"boundary_tags":bt,"region_offsets":cp,"region_tags":ct,
            "row_offsets":rp,"row_columns":rc}
    # This is a NEW layout identity, not the legacy serial METIS fingerprint.
    # Bind the exact field bytes, ordered rank identities and source checksum.
    digest=hashlib.sha256()
    for key,v in sorted(arrays.items()):
        digest.update(key.encode()+b"\0"+v.dtype.str.encode()+b"\0")
        digest.update(np.array([len(v)],dtype=I64).tobytes());digest.update(v.tobytes())
    local_digest=digest.hexdigest();rank_digests=comm.allgather(local_digest)
    fingerprint=int.from_bytes(hashlib.sha256(
        b"EONMesh-native-packed-v1\0"+bytes.fromhex(meta["hdf5_sha256"])+
        b"".join(bytes.fromhex(v) for v in rank_digests)).digest()[:8],"little")
    arrays["fingerprint"]=np.array([fingerprint],dtype=U64)
    rank_counts=comm.allgather({"owned_nodes":owned,"local_nodes":len(ni),"cells":len(local),
                               "exterior_faces":len(ext),"adjacency_entries":len(rc)})
    report={"format":1,"schema":"eonsim.native-packed-tet4-v1","parts":comm.size,
            "global_nodes":meta["global_nodes"],"global_cells":meta["global_cells"],
            "source_hdf5_sha256":meta["hdf5_sha256"],"source_receipt_sha256":receipt_hash,
            "fingerprint":str(fingerprint),"rank_array_sha256":rank_digests,"rank_counts":rank_counts}
    return arrays,report


def _file(comm,path,arrays,write):
    h5=_h5(comm)
    with h5.File(path,"w" if write else "r",driver="mpio",comm=comm) as f:
        schema=np.array([1,comm.size],dtype=I64)
        if write:
            d=f.create_dataset("schema",shape=(2,),dtype=I64)
            _io(h5,d,0,schema if comm.rank==0 else schema[:0],True)
            f.create_group("data");f.create_group("offsets")
        else:
            phase(comm,lambda:_equal(f["schema"][:],schema,"packed schema mismatch"))
            phase(comm,lambda:_equal(sorted(f["data"].keys()),sorted(arrays),"packed field set mismatch"))
            phase(comm,lambda:_equal(sorted(f["offsets"].keys()),sorted(arrays),"packed offset field set mismatch"))
        for name,a in sorted(arrays.items()):
            a=np.ascontiguousarray(a)
            off=np.r_[0,np.cumsum(comm.allgather(len(a)),dtype=np.int64)]
            if write:
                d=f["data"].create_dataset(name,shape=(int(off[-1]),),dtype=a.dtype)
                _io(h5,d,int(off[comm.rank]),a,True)
                d=f["offsets"].create_dataset(name,shape=off.shape,dtype=I64)
                _io(h5,d,0,off if comm.rank==0 else off[:0],True)
            else:
                d=f["data"][name]
                def check():
                    if d.shape!=(int(off[-1]),) or d.dtype!=a.dtype:
                        raise ValueError("packed field shape/type differs")
                    _equal(f["offsets"][name][:],off,"packed offsets differ")
                phase(comm,check)
                got=_io(h5,d,int(off[comm.rank]),np.empty_like(a),False)
                phase(comm,lambda:_equal(got,a,"packed rank readback differs: "+name))
        if write:f.flush()


def export(comm,source,destination):
    source=Path(source).resolve();dest=Path(destination).absolute()
    def setup():
        if comm.rank==0:
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            if dest.resolve()==source or source in dest.resolve().parents or dest.resolve() in source.parents:
                raise ValueError("output must be separate from source")
            dest.parent.mkdir(parents=True,exist_ok=True)
            return TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-native-packed-")
    temp=phase(comm,setup);stage=Path(comm.bcast(temp.name if comm.rank==0 else None,root=0))
    try:
        arrays,meta=construct(comm,source)
        _file(comm,stage/"partition.h5",arrays,True)
        _file(comm,stage/"partition.h5",arrays,False)
        def publish():
            if comm.rank==0:
                if _hash(source/"mesh.h5")!=meta["source_hdf5_sha256"]:raise ValueError("input changed during export")
                (stage/"manifest.yaml").write_text(f"version: 1\nranks: {comm.size}\nglobal_nodes: {meta['global_nodes']}\nglobal_cells: {meta['global_cells']}\n")
                result={**meta,"partition_sha256":_hash(stage/"partition.h5"),
                        "manifest_sha256":_hash(stage/"manifest.yaml"),
                        "scope":"native packed partition, collective writer and independent rank reader"}
                _write_json(stage/"packed.json",result)
                if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
                stage.rename(dest);return result
        result=phase(comm,publish);return comm.bcast(result,root=0)
    finally:
        if temp is not None:temp.cleanup()


def verify(comm,source,destination):
    root=Path(destination)
    def receipt():
        if {p.name for p in root.iterdir()}!={"partition.h5","manifest.yaml","packed.json"}:
            raise ValueError("packed file set differs")
        rec=load_json(root/"packed.json")
        if comm.rank==0 and (_hash(root/"partition.h5")!=rec["partition_sha256"] or
            _hash(root/"manifest.yaml")!=rec["manifest_sha256"]):raise ValueError("packed file digest mismatch")
        return rec
    rec=phase(comm,receipt);a,meta=construct(comm,source)
    phase(comm,lambda:_equal([rec[k]==v for k,v in meta.items()],[True]*len(meta),"packed receipt differs"))
    _file(comm,root/"partition.h5",a,False)
    return rec


def main(argv=None):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["export","check"])
    p.add_argument("source",type=Path);p.add_argument("destination",type=Path)
    a=p.parse_args(argv)
    try:
        result=(export if a.action=="export" else verify)(comm,a.source,a.destination)
        if comm.rank==0:print(json.dumps(result,allow_nan=False),flush=True)
        return 0
    except Exception as exc:
        print(f"rank {comm.rank}: {exc}",file=sys.stderr,flush=True);comm.Abort(1);return 1


if __name__=="__main__":raise SystemExit(main())
