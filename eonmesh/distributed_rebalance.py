"""Distributed weighted Morton rebalance of a verified refined Tet4 HDF5 layout.

No central mesh gather. Retain global IDs, connectivity, material labels,
physical faces and nested parent/midpoint lineage; only rank ownership and
ghost adjacency change. This is a spatial partition candidate, not METIS,
runtime measurement, solver-state migration or native EONSim input.
"""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from .bundle import _hash,_write_json
from .config import keys,load_json,number
from .distributed import phase,exchange,_route,_groups,_faces,_nodes,_global_ids
from .distributed_refine import _lineage_file
from .parallel_hdf5 import _h5,_io,_offsets,_file,GROUPS
from .quality import _metrics,_OUTWARD


def settings(cfg):
    keys(cfg,(),("region_weights","selection"))
    weights=cfg.get("region_weights",{"10":1,"20":1})
    if not isinstance(weights,dict) or set(weights)!={"10","20"} or any(
            type(x) is not int or not 1<=x<=1000000 for x in weights.values()):
        raise ValueError("region_weights must contain positive integer costs for 10 and 20")
    result={"region_weights":weights}
    if "selection" in cfg:
        raw=cfg["selection"]
        keys(raw,(),("max_cut_growth","max_migration_fraction","min_peak_reduction",
                     "communication_weight","migration_weight"))
        p={k:number(raw.get(k,d),k,positive=False) for k,d in
           (("max_cut_growth",.1),("max_migration_fraction",.75),("min_peak_reduction",.05),
            ("communication_weight",.25),("migration_weight",.05))}
        if any(v<0 for v in p.values()) or p["max_migration_fraction"]>1 or p["min_peak_reduction"]>1:
            raise ValueError("invalid joint partition selection thresholds")
        result["selection"]=p
    return result


def _read_rows(comm,file,name,offsets,shape,dtype):
    n=int(offsets[comm.rank+1]-offsets[comm.rank]);d=file[name]
    want=(int(offsets[-1]),)+shape
    def check():
        if d.shape!=want or d.dtype!=np.dtype(dtype):raise ValueError("distributed dataset shape/type differs: "+name)
    phase(comm,check)
    return _io(_h5(comm),d,int(offsets[comm.rank]),np.empty((n,)+shape,dtype=dtype),False)


def load(comm,root):
    root=Path(root)
    def receipt():
        names={p.name for p in root.iterdir()}
        if names!={"mesh.h5","lineage.h5","refinement.json"}:
            raise ValueError("input must be a published distributed refinement artifact")
        report=load_json(root/"refinement.json")
        if (report["method"]!="distributed-unanimous-edge-star-v1" or report["parts"]!=comm.size
                or report["driver"]!="mpio" or report["has_anatomy"]):
            raise ValueError("unsupported refined layout or communicator")
        if comm.rank==0 and (_hash(root/"mesh.h5")!=report["hdf5_sha256"]
                             or _hash(root/"lineage.h5")!=report["lineage_sha256"]):
            raise ValueError("refined input checksum differs")
        return report
    meta=phase(comm,receipt)
    if len(set(comm.allgather(json.dumps(meta,sort_keys=True))))!=1:raise ValueError("inconsistent input receipts")
    h5=_h5(comm);arrays={}
    shapes={"coordinates":(3,),"cells":(4,),"adjacency":(4,3),"physical_faces":(9,)}
    with h5.File(root/"mesh.h5","r",driver="mpio",comm=comm) as f:
        def header():
            if (f.attrs["schema"]!="eonmesh.distributed-tet4" or f.attrs["version"]!=1 or
                    f.attrs["parts"]!=comm.size or f.attrs["source_partition_sha256"]!=meta["source_partition_sha256"]):
                raise ValueError("refined HDF5 header differs")
        phase(comm,header)
        for group,names in GROUPS.items():
            off=_offsets(meta,group)
            phase(comm,lambda:_equal(f["rank_offsets"][group][:],off))
            for name in names:
                arrays[name]=_read_rows(comm,f,f"{group}/{name}",off,shapes.get(name,()),
                                        np.float64 if name=="coordinates" else np.int64)
    with h5.File(root/"lineage.h5","r",driver="mpio",comm=comm) as f:
        co=_offsets(meta,"cells");mo=np.r_[0,np.cumsum([r["midpoints"] for r in meta["rank_counts"]],dtype=np.int64)]
        phase(comm,lambda:_equal(f["parent_cell_ids_offsets"][:],co))
        phase(comm,lambda:_equal(f["midpoint_edges_offsets"][:],mo))
        parents=_read_rows(comm,f,"parent_cell_ids",co,(),np.int64)
        mids=_read_rows(comm,f,"midpoint_edges",mo,(3,),np.int64)
    return arrays,parents,mids,meta


def _equal(a,b):
    if not np.array_equal(a,b):raise ValueError("distributed arrays differ")


def _directory_coordinates(comm,ids,xyz,query):
    """Route owned coordinates and return only the requested nodal records."""
    bits=xyz.copy();bits[bits==0]=0.
    rows=np.column_stack((ids,np.full(len(ids),comm.rank),bits.view(np.int64)))
    directory=exchange(comm,rows,_route(ids,comm.size))
    req=np.column_stack((query,np.full(len(query),comm.rank)))
    requests=exchange(comm,req,_route(query,comm.size))
    def answer():
        d=directory[np.argsort(directory[:,0])]
        if len(np.unique(d[:,0]))!=len(d):raise ValueError("duplicate owned coordinate")
        i=np.searchsorted(d[:,0],requests[:,0])
        if np.any(i>=len(d)) or not np.array_equal(d[i,0],requests[:,0]):raise ValueError("missing owned coordinate")
        return np.column_stack((requests[:,1],d[i]))
    reply=phase(comm,answer);got=exchange(comm,reply,reply[:,0])
    def local():
        g=got[np.argsort(got[:,1])]
        _equal(g[:,1],query)
        return np.ascontiguousarray(g[:,3:]).view(np.float64),g[:,2]
    return phase(comm,local)


def _node_owners(comm,ids):
    q=np.column_stack((ids,np.full(len(ids),comm.rank)))
    got=exchange(comm,q,_route(ids,comm.size))
    def answer():
        a,start,count=_groups(got,1)
        owner=np.minimum.reduceat(a[:,1],start) if len(start) else np.empty(0,dtype=np.int64)
        return np.column_stack((a,np.repeat(owner,count)))
    out=phase(comm,answer);result=exchange(comm,out,out[:,1])
    def local():
        result_sorted=result[np.argsort(result[:,0])]
        _equal(result_sorted[:,0],ids)
        return result_sorted[:,2]
    return phase(comm,local)


def _physical(d,adj,physical):
    t=d["cells"];ids=d["cell_ids"];r=d["regions"]
    f=t[:,_OUTWARD].reshape(-1,3);n=adj.reshape(-1,3);owner=np.repeat(ids,4);region=np.repeat(r,4)
    take=(n[:,0]==0)|((n[:,0]>0)&(region<n[:,2]))
    expected={tuple(sorted(v)):(tuple(v),int(i),int(j[0]),int(k)) for v,i,j,k in zip(f[take],owner[take],n[take],region[take])}
    def winding(x):
        a,b,c=x;return (a>b)^(b>c)^(a>c)
    for row in physical:
        fid,x,y,z,tag,other,i,j,k=map(int,row)
        key=tuple(sorted((x,y,z)))
        if key not in expected:raise ValueError("unexpected physical face")
        v,owner,neighbor,region=expected.pop(key)
        if (i,j,k)!=(owner,neighbor,region) or winding(v)!=winding((x,y,z)):
            raise ValueError("physical face topology differs")
        if j:
            if tag!=3 or other!=13 or k!=10:raise ValueError("invalid material face tags")
        elif other!=0 or not (tag in (1,2,3) or tag>=100 if k==10 else tag in (11,12,14)):
            raise ValueError("invalid exterior face tags")
    if expected:raise ValueError("missing physical faces")


def _local_mesh(comm,a):
    ids=np.unique(a["cells"])
    xyz,owner=_directory_coordinates(comm,a["node_ids"],a["coordinates"],ids)
    return {"own":np.arange(len(a["cell_ids"])),"cell_ids":a["cell_ids"],"cells":a["cells"],
            "regions":a["regions"],"anatomy":a["anatomy"],"node_ids":ids,"points":xyz,
            "node_ranks":owner,"node_incident":np.ones(len(ids),dtype=np.int64)}


def _check_mesh(comm,a,meta):
    d=_local_mesh(comm,a)
    def geometry():
        if (not len(d["cells"]) or np.any(d["node_ids"]<=0) or
                not np.isin(d["regions"],[10,20]).all() or np.any(d["anatomy"])):
            raise ValueError("invalid owned cells/regions")
        v,q=_metrics(d["points"],np.searchsorted(d["node_ids"],d["cells"]))
        _physical(d,a["adjacency"],a["physical_faces"])
        return v,q
    v,q=phase(comm,geometry)
    node=_nodes(comm,d)
    phase(comm,lambda:_equal(node["node_ids"],a["node_ids"]))
    phase(comm,lambda:_equal(node["coordinates"],a["coordinates"]))
    adj,cut,_=_faces(comm,d)
    phase(comm,lambda:_equal(adj,a["adjacency"]))
    flat=adj.reshape(-1,3);ghost=np.unique(flat[(flat[:,1]>=0)&(flat[:,1]!=comm.rank),:2],axis=0)
    phase(comm,lambda:_equal(ghost,np.column_stack((a["ghost_ids"],a["ghost_ranks"]))))
    from mpi4py import MPI
    if (int(comm.allreduce(cut,op=MPI.SUM))!=meta["cut_faces"] or
            _global_ids(comm,a["node_ids"])!=meta["global_nodes"] or
            _global_ids(comm,a["cell_ids"])!=meta["global_cells"] or
            _global_ids(comm,a["physical_faces"][:,0])!=meta["global_physical_faces"]):
        raise ValueError("input distributed global topology counts differ")
    return d,v,q


def morton(points,low,high):
    """63-bit integer Morton keys, normalized on a global box."""
    span=np.asarray(high)-low
    q=np.divide(points-low,span,out=np.zeros_like(points,dtype=float),where=span>0)
    x=np.rint(np.clip(q,0,1)*((1<<21)-1)).astype(np.uint64)
    code=np.zeros(len(x),dtype=np.uint64)
    for bit in range(21):
        for axis in range(3):
            code|=((x[:,axis]>>bit)&1)<<(3*bit+axis)
    return code.astype(np.int64)


def destinations(comm,centers,ids,cost):
    """Distributed sample-sort key directory and weighted prefix partition."""
    from mpi4py import MPI
    low=np.empty(3);high=np.empty(3)
    comm.Allreduce(centers.min(axis=0),low,op=MPI.MIN);comm.Allreduce(centers.max(axis=0),high,op=MPI.MAX)
    code=morton(centers,low,high)
    order=np.lexsort((ids,code))
    sample_ids=order[np.linspace(0,len(order)-1,min(64,len(order)),dtype=int)]
    samples=sorted(v for batch in comm.allgather(list(zip(code[sample_ids].tolist(),ids[sample_ids].tolist()))) for v in batch)
    split=[samples[min(len(samples)-1,len(samples)*i//comm.size)] for i in range(1,comm.size)]
    route=np.array([bisect_right(split,(int(k),int(i))) for k,i in zip(code,ids)],dtype=np.int32)
    records=np.column_stack((code,ids,np.full(len(ids),comm.rank),cost))
    got=exchange(comm,records,route)
    got=got[np.lexsort((got[:,1],got[:,0]))]
    weight=int(got[:,3].sum(dtype=np.int64));total=int(comm.allreduce(weight,op=MPI.SUM))
    if total<=0 or total>np.iinfo(np.int64).max//(2*comm.size):raise ValueError("weighted prefix integer overflow")
    offset=comm.exscan(weight,op=MPI.SUM);offset=0 if offset is None else int(offset)
    prefix=np.cumsum(got[:,3],dtype=np.int64)-got[:,3]+offset
    target=((2*prefix+got[:,3])*comm.size)//(2*total)
    reply=np.column_stack((got[:,1:3],target))
    out=exchange(comm,reply,reply[:,1])
    def local():
        a=out[np.argsort(out[:,0])]
        _equal(a[:,0],ids)
        return a[:,2]
    return phase(comm,local)


def _assignment_metrics(comm,a,dest,cost):
    """Predict exact cut faces and loads before migrating any geometry."""
    from mpi4py import MPI
    ids=a["cell_ids"];adj=a["adjacency"]
    local=phase(comm,lambda:np.column_stack((ids,dest)))
    directory=exchange(comm,local,_route(ids,comm.size))
    neighbor=adj[:,:,0]
    needed=np.unique(neighbor[neighbor>0])
    requests=exchange(comm,np.column_stack((needed,np.full(len(needed),comm.rank))),
                      _route(needed,comm.size))
    def answer():
        d=directory[np.argsort(directory[:,0])]
        if len(np.unique(d[:,0]))!=len(d):raise ValueError("duplicate assignment ID")
        i=np.searchsorted(d[:,0],requests[:,0])
        if np.any(i>=len(d)) or not np.array_equal(d[i,0],requests[:,0]):
            raise ValueError("missing assignment for adjacent cell")
        return np.column_stack((requests[:,1],d[i]))
    reply=phase(comm,answer);got=exchange(comm,reply,reply[:,0])
    def measure():
        got_order=got[np.argsort(got[:,1])]
        _equal(got_order[:,1],needed)
        # Count each interior face once, by smaller global cell ID.
        take=(neighbor>ids[:,None])
        other=neighbor[take]
        n=got_order[np.searchsorted(needed,other),2]
        cut=int(np.count_nonzero(np.broadcast_to(dest[:,None],neighbor.shape)[take]!=n))
        loads=np.zeros(comm.size,dtype=np.int64);np.add.at(loads,dest,cost)
        counts=np.bincount(dest,minlength=comm.size).astype(np.int64)
        return cut,loads,counts
    cut,load,count=phase(comm,measure)
    all_load=np.empty_like(load);all_count=np.empty_like(count)
    comm.Allreduce(load,all_load,op=MPI.SUM);comm.Allreduce(count,all_count,op=MPI.SUM)
    moved=int(comm.allreduce(int(np.count_nonzero(dest!=comm.rank)),op=MPI.SUM))
    return {"loads":all_load.tolist(),"cells":all_count.tolist(),
            "cut_faces":int(comm.allreduce(cut,op=MPI.SUM)),"migrated_cells":moved}


def _evaluate_candidate(baseline,candidate,policy):
    peak=max(baseline["loads"]);n=sum(baseline["cells"]);cuts=baseline["cut_faces"]
    new_peak=max(candidate["loads"])
    reasons=[]
    if min(candidate["cells"])<=0:reasons.append("empty_rank")
    if new_peak>peak*(1-policy["min_peak_reduction"])+1e-12:reasons.append("peak_reduction")
    if candidate["cut_faces"]>cuts*(1+policy["max_cut_growth"])+1e-12:reasons.append("cut_growth")
    if candidate["migrated_cells"]>n*policy["max_migration_fraction"]+1e-12:reasons.append("migration_budget")
    def score(row):
        return (max(row["loads"])/peak+policy["communication_weight"]*row["cut_faces"]/max(cuts,1)
                +policy["migration_weight"]*row["migrated_cells"]/n)
    value=score(candidate);original=score(baseline)
    if value>=original-1e-14:reasons.append("joint_score")
    return {"eligible":not reasons,"reasons":reasons,"score":value,"baseline_score":original}


def _joint_destinations(comm,centers,a,cost,policy):
    """Evaluate axis-order Morton alternatives with distributed cut queries.

    No geometry migration is attempted until one candidate passes the
    computation/communication/migration limits. The original partition
    is always retained as an eligible fallback.
    """
    from itertools import permutations
    ids=a["cell_ids"];original=np.full(len(ids),comm.rank,dtype=np.int64)
    base=_assignment_metrics(comm,a,original,cost)
    records={};chosen="baseline";chosen_dest=original;best=None
    for axes in permutations(range(3)):
        name="morton-"+"".join(str(i) for i in axes)
        dest=destinations(comm,centers[:,axes],ids,cost)
        candidate=_assignment_metrics(comm,a,dest,cost)
        gate=_evaluate_candidate(base,candidate,policy)
        records[name]={**candidate,**gate}
        if gate["eligible"]:
            score=(gate["score"],candidate["cut_faces"],candidate["migrated_cells"],name)
            if best is None or score<best:
                best=score;chosen=name;chosen_dest=dest
    predicted=base if chosen=="baseline" else {k:records[chosen][k] for k in base}
    return chosen_dest,{"baseline":base,"candidates":records,"selected":chosen,"predicted":predicted}


def _weights(comm,path,meta,a,cfg):
    if path is None:
        return np.where(a["regions"]==10,cfg["region_weights"]["10"],cfg["region_weights"]["20"]).astype(np.int64)
    h5=_h5(comm);off=_offsets(meta,"cells")
    with h5.File(path,"r",driver="mpio",comm=comm) as f:
        phase(comm,lambda:_equal(np.asarray(str(f.attrs["source_hdf5_sha256"])),np.asarray(meta["hdf5_sha256"])))
        ids=_read_rows(comm,f,"cell_ids",off,(),np.int64)
        cost=_read_rows(comm,f,"cell_cost",off,(),np.int64)
    def validate():
        _equal(ids,a["cell_ids"])
        if np.any(cost<=0) or np.any(cost>1000000):raise ValueError("invalid per-cell integer cost")
    phase(comm,validate);return cost


def _migrate_lineage(comm,old_mids,node):
    ids=node["node_ids"]
    owner=exchange(comm,np.column_stack((ids,np.full(len(ids),comm.rank))),_route(ids,comm.size))
    mids=exchange(comm,old_mids,_route(old_mids[:,0],comm.size))
    def send():
        o=owner[np.argsort(owner[:,0])];ix=np.searchsorted(o[:,0],mids[:,0])
        if np.any(ix>=len(o)) or not np.array_equal(o[ix,0],mids[:,0]):raise ValueError("missing migrated midpoint owner")
        return np.column_stack((o[ix,1],mids))
    routed=phase(comm,send);got=exchange(comm,routed,routed[:,0])
    a=got[:,1:];return a[np.argsort(a[:,0])]


def rebalance(comm,source,config,cost_path=None):
    from mpi4py import MPI
    cfg=settings(config);a,parents,mids,meta=load(comm,source)
    d,old_v,old_q=_check_mesh(comm,a,meta)
    cost=_weights(comm,cost_path,meta,a,cfg)
    old_loads=comm.allgather(int(cost.sum()))
    cell_xyz=d["points"][np.searchsorted(d["node_ids"],d["cells"])]
    centers=cell_xyz.mean(axis=1);selection=None
    if "selection" in cfg:
        dest,selection=_joint_destinations(comm,centers,a,cost,cfg["selection"])
    else:dest=destinations(comm,centers,a["cell_ids"],cost)
    moved=int(comm.allreduce(int(np.count_nonzero(dest!=comm.rank)),op=MPI.SUM))
    bits=np.ascontiguousarray(cell_xyz.reshape(-1,12)).view(np.int64)
    records=np.column_stack((a["cell_ids"],a["regions"],a["cells"],parents,cost,bits))
    got=exchange(comm,records,dest)
    physical=a["physical_faces"];ix=np.searchsorted(a["cell_ids"],physical[:,6])
    phase(comm,lambda:_equal(a["cell_ids"][ix],physical[:,6]))
    faces=exchange(comm,physical,dest[ix]);faces=faces[np.argsort(faces[:,0])]
    def local():
        rows=got[np.argsort(got[:,0])]
        if not len(rows):raise ValueError("weighted partition would create an empty rank")
        cells=rows[:,2:6];ids=np.unique(cells)
        coords=np.ascontiguousarray(rows[:,8:]).view(np.float64).reshape(-1,3)
        coords[coords==0]=0.
        order=np.argsort(cells.ravel());q=coords[order];node= cells.ravel()[order]
        first=np.r_[True,node[1:]!=node[:-1]]
        if np.any(np.any(q[1:]!=q[:-1],axis=1)&(~first[1:])):raise ValueError("migrated coordinate copies differ")
        _equal(node[first],ids)
        xyz=q[first]
        v,quality=_metrics(xyz,np.searchsorted(ids,cells))
        new={"own":np.arange(len(rows)),"cell_ids":rows[:,0],"cells":cells,"regions":rows[:,1],
             "anatomy":np.zeros(len(rows),dtype=np.int64),"node_ids":ids,"points":xyz,
             "node_incident":np.ones(len(ids),dtype=np.int64)}
        return new,rows[:,6],rows[:,7],v,quality
    new,parent,weights,v,q=phase(comm,local)
    new["node_ranks"]=_node_owners(comm,new["node_ids"])
    nodes=_nodes(comm,new);adj,cut,received=_faces(comm,new)
    phase(comm,lambda:_physical(new,adj,faces))
    if (_global_ids(comm,nodes["node_ids"])!=meta["global_nodes"] or _global_ids(comm,new["cell_ids"])!=meta["global_cells"]
            or _global_ids(comm,faces[:,0])!=meta["global_physical_faces"]):
        raise ValueError("rebalance changed global mesh counts")
    midpoint=_migrate_lineage(comm,mids,nodes)
    if int(comm.allreduce(len(midpoint),op=MPI.SUM))!=meta["accepted_edges"]:
        raise ValueError("rebalance lost midpoint lineage")
    flat=adj.reshape(-1,3);ghost=np.unique(flat[(flat[:,1]>=0)&(flat[:,1]!=comm.rank),:2],axis=0)
    after_loads=comm.allgather(int(weights.sum()))
    if sum(old_loads)!=sum(after_loads):raise ValueError("rebalance changed total integer cost")
    volumes={}
    for k in (10,20):
        before=float(comm.allreduce(float(old_v[a["regions"]==k].sum()),op=MPI.SUM))
        after=float(comm.allreduce(float(v[new["regions"]==k].sum()),op=MPI.SUM))
        if not np.isclose(before,after,rtol=1e-12,atol=0):raise ValueError("rebalance changed region volume")
        volumes[str(k)]={"before":before,"after":after}
    arrays={**nodes,"cell_ids":new["cell_ids"],"cells":new["cells"],"regions":new["regions"],
            "anatomy":new["anatomy"],"adjacency":adj,"physical_faces":faces,
            "ghost_ids":ghost[:,0],"ghost_ranks":ghost[:,1]}
    counts=comm.allgather({"owned_cells":len(parent),"owned_nodes":len(nodes["node_ids"]),
        "ghost_cells":len(ghost),"physical_faces":len(faces),"directory_face_records":received,"midpoints":len(midpoint)})
    cut_after=int(comm.allreduce(cut,op=MPI.SUM))
    if selection is not None:
        observed={"loads":after_loads,"cells":[v["owned_cells"] for v in counts],
                  "cut_faces":cut_after,"migrated_cells":moved}
        if observed!=selection["predicted"]:raise ValueError("predicted partition costs differ from actual migration")
        selection["observed"]=observed
    report={**{k:meta[k] for k in ("format","parts","source_partition_sha256","source_manifest_sha256",
                  "global_cells","global_nodes","global_physical_faces","has_anatomy","input_cells","input_nodes","accepted_edges")},
             "rank_counts":counts,"cut_faces":cut_after,"cut_faces_before":meta["cut_faces"],
             "method":"distributed-weighted-morton-v1","settings":cfg,
             "source_hdf5_sha256":meta["hdf5_sha256"],"source_lineage_sha256":meta["lineage_sha256"],
             "cost_sha256":phase(comm,lambda:_hash(cost_path) if cost_path else None),
             "load_before":old_loads,"load_after":after_loads,"migrated_cells":moved,
             "peak_weight_improved":max(after_loads)<max(old_loads),"regional_volumes":volumes,
             "scope":"synthetic or explicit supplied costs, geometry and lineage preserved, no solver-state migration"}
    if selection is not None:report["selection"]=selection
    return arrays,parent,midpoint,report


def export(comm,source,destination,config,cost_path=None):
    from mpi4py import MPI
    dest=Path(destination).absolute();source=Path(source).resolve()
    def prepare():
        if comm.rank==0:
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            if source==dest.resolve() or source in dest.resolve().parents or dest.resolve() in source.parents:
                raise ValueError("output must be separate from input")
            dest.parent.mkdir(parents=True,exist_ok=True)
            return TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-rebalance-")
    temp=phase(comm,prepare);stage=Path(comm.bcast(temp.name if comm.rank==0 else None,root=0))
    try:
        start=time.perf_counter();a,parent,mids,meta=rebalance(comm,source,config,cost_path)
        elapsed=comm.allreduce(time.perf_counter()-start,op=MPI.MAX)
        for write in (True,False):
            _file(comm,stage/"mesh.h5",a,meta,write)
            _lineage_file(comm,stage/"lineage.h5",parent,mids,meta,write)
        def publish():
            if comm.rank==0:
                if _hash(source/"mesh.h5")!=meta["source_hdf5_sha256"] or _hash(source/"lineage.h5")!=meta["source_lineage_sha256"]:
                    raise ValueError("source changed during rebalance")
                if cost_path is not None and _hash(cost_path)!=meta["cost_sha256"]:raise ValueError("cost file changed")
                report={**meta,"rebalance_seconds":elapsed,"driver":"mpio",
                        "hdf5_sha256":_hash(stage/"mesh.h5"),"lineage_sha256":_hash(stage/"lineage.h5")}
                _write_json(stage/"rebalance.json",report)
                if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
                stage.rename(dest);return report
        result=phase(comm,publish);return comm.bcast(result,root=0)
    finally:
        if temp is not None:temp.cleanup()


def main(argv=None):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path);ap.add_argument("destination",type=Path)
    ap.add_argument("--settings",type=Path,required=True);ap.add_argument("--costs",type=Path)
    a=ap.parse_args(argv)
    try:
        cfg=phase(comm,lambda:load_json(a.settings))
        result=export(comm,a.source,a.destination,cfg,a.costs)
        if comm.rank==0:print(json.dumps(result,allow_nan=False),flush=True)
        return 0
    except Exception as exc:
        print(f"rank {comm.rank}: {exc}",file=sys.stderr,flush=True);comm.Abort(1);return 1


if __name__=="__main__":raise SystemExit(main())
