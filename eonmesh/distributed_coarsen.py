"""Exact inverse of selected complete edge stars in a checked one-pass mesh.

Replays the original refinement and checks its published HDF5 arrays and
lineage before restoring any parent. Retained midpoint IDs are compacted
collectively. No global mesh gather, arbitrary edge collapse, field
restriction, or coarse solver restart is claimed.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from .bundle import _hash,_write_json
from .config import keys,load_json
from .distributed import phase,exchange,_route,_faces,_nodes,_global_ids,load_shard,reconstruct
from .distributed_refine import refine as replay,_mutate,_physical_after,_prefix,_coordinates,_lineage_file
from .parallel_hdf5 import _h5,_file
from .quality import _metrics


def settings(cfg):
    keys(cfg,("source_refinement_sha256",),("remove_all","remove_midpoint_ids"))
    digest=cfg["source_refinement_sha256"]
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid source refinement digest")
    all_=cfg.get("remove_all",False)
    if type(all_) is not bool:raise ValueError("remove_all must be boolean")
    ids=cfg.get("remove_midpoint_ids",[])
    if (not isinstance(ids,list) or any(type(i) is not int or i<=0 for i in ids)
            or len(set(ids))!=len(ids) or all_==bool(ids)):
        raise ValueError("provide remove_all=true or distinct midpoint IDs, not both")
    return {"source_refinement_sha256":digest,"remove_all":all_,"remove_midpoint_ids":sorted(ids)}


def _same(a,b,message):
    if not np.array_equal(a,b):raise ValueError(message)


def _verified_input(comm,source,refined,config,marking):
    """Recompute original refinement and compare all published arrays."""
    refined=Path(refined)
    def receipt():
        if {p.name for p in refined.iterdir()}!={"mesh.h5","lineage.h5","refinement.json"}:
            raise ValueError("expected original one-pass refinement artifact")
        path=refined/"refinement.json";digest=_hash(path)
        if digest!=config["source_refinement_sha256"]:raise ValueError("coarsening source refinement identity differs")
        rec=load_json(path)
        if rec["method"]!="distributed-unanimous-edge-star-v1" or rec["parts"]!=comm.size:
            raise ValueError("coarsening requires original refinement owners and rank count")
        if comm.rank==0 and (_hash(refined/"mesh.h5")!=rec["hdf5_sha256"] or
                            _hash(refined/"lineage.h5")!=rec["lineage_sha256"]):
            raise ValueError("refined input checksum differs")
        return rec
    rec=phase(comm,receipt)
    if len(set(comm.allgather(json.dumps(rec,sort_keys=True))))!=1:raise ValueError("inconsistent source receipts")
    a,parent,mids,meta=replay(comm,source,rec["settings"],marking)
    phase(comm,lambda:_same([rec.get(k)==v for k,v in meta.items()],[True]*len(meta),"refinement replay receipt differs"))
    _file(comm,refined/"mesh.h5",a,meta,False)
    _lineage_file(comm,refined/"lineage.h5",parent,mids,meta,False)
    return a,parent,mids,meta,rec


def _retained(comm,arrays,parents,mids,old,meta,cfg):
    """Query midpoint identities needed by local children, remap retained IDs."""
    from mpi4py import MPI
    n=meta["input_nodes"];highest=meta["global_nodes"]
    remove=set(cfg["remove_midpoint_ids"])
    if not cfg["remove_all"] and any(i<=n or i>highest for i in remove):
        raise ValueError("requested ID is not an inserted midpoint")
    keep=np.array([not cfg["remove_all"] and int(row[0]) not in remove for row in mids],dtype=bool)
    count=int(comm.allreduce(int(np.count_nonzero(keep)),op=MPI.SUM))
    removed=meta["accepted_edges"]-count
    if removed<=0 or (not cfg["remove_all"] and removed!=len(remove)):
        raise ValueError("coarsening did not identify every selected edge star")
    off=_prefix(comm,int(np.count_nonzero(keep)))
    compact=np.zeros(len(mids),dtype=np.int64)
    compact[keep]=n+off+np.arange(1,int(np.count_nonzero(keep))+1)
    # old midpoint, original endpoints, compact ID (zero means restored),
    # original midpoint owner. Query only local child-used midpoint IDs.
    records=np.column_stack((mids,compact,np.full(len(mids),comm.rank)))
    directory=exchange(comm,records,_route(mids[:,0],comm.size))
    new_ids=np.unique(arrays["cells"][arrays["cells"]>n])
    requests=exchange(comm,np.column_stack((new_ids,np.full(len(new_ids),comm.rank))),
                      _route(new_ids,comm.size))
    def respond():
        d=directory[np.argsort(directory[:,0])]
        if len(np.unique(d[:,0]))!=len(d):raise ValueError("duplicate original midpoint identity")
        pos=np.searchsorted(d[:,0],requests[:,0])
        if np.any(pos>=len(d)) or not np.array_equal(d[pos,0],requests[:,0]):
            raise ValueError("missing midpoint in refinement lineage")
        return np.column_stack((requests[:,1],d[pos]))
    reply=phase(comm,respond);got=exchange(comm,reply,reply[:,0])
    def commits():
        q=got[np.argsort(got[:,1])]
        _same(q[:,1],new_ids,"incomplete midpoint directory")
        lookup={int(row[1]):tuple(map(int,row[2:])) for row in q}
        own=old["own"];cid=old["cell_ids"][own];t=old["cells"][own]
        order=np.argsort(parents,kind="stable")
        starts=np.searchsorted(parents[order],cid,side="left")
        ends=np.searchsorted(parents[order],cid,side="right")
        if np.any(ends-starts<1) or np.any(ends-starts>2) or int(np.sum(ends-starts))!=len(parents):
            raise ValueError("invalid original parent incidence")
        result=[]
        for row,cell_id,i,j in zip(t,cid,starts,ends):
            children=arrays["cells"][order[i:j]]
            mids_here=np.unique(children[children>n])
            if j-i==1:
                if len(mids_here) or not np.array_equal(children[0],row):raise ValueError("unchanged parent differs")
                continue
            if len(mids_here)!=1:raise ValueError("parent children do not share one midpoint")
            m=int(mids_here[0]);u,v,mid,owner=lookup[m]
            if u not in row or v not in row:raise ValueError("lineage edge not incident to parent")
            a=row.copy();b=row.copy();a[a==v]=m;b[b==u]=m
            expected=sorted([tuple(a),tuple(b)])
            if sorted(map(tuple,children))!=expected:raise ValueError("refined children are not exact original bisection")
            if mid:result.append((int(cell_id),comm.rank,u,v,mid,owner))
        return np.asarray(result,dtype=np.int64).reshape(-1,6)
    return phase(comm,commits),count,removed


def coarsen(comm,source,refined,config,marking=None):
    from mpi4py import MPI
    cfg=settings(config)
    a,parent,mids,meta,rec=_verified_input(comm,source,refined,cfg,marking)
    original,orig_meta=reconstruct(comm,source)
    d=phase(comm,lambda:load_shard(source,comm.rank,comm.size))
    if orig_meta["source_partition_sha256"]!=meta["source_partition_sha256"] or d["receipt_sha256"]!=orig_meta["source_partition_sha256"]:
        raise ValueError("original partition differs")
    commits,retained,removed=_retained(comm,a,parent,mids,d,meta,cfg)
    own=d["own"];t=d["cells"][own];r=d["regions"][own]
    def parent_geometry():
        local=_coordinates(d["node_ids"],d["points"],t)
        return _metrics(local.reshape(-1,3),np.arange(4*len(t)).reshape(-1,4))[0]
    volumes=phase(comm,parent_geometry)
    new,parents,midpoints,vol,quality=_mutate(comm,d,original,commits,volumes,
                                             orig_meta["global_nodes"],orig_meta["global_cells"])
    node=_nodes(comm,new);adj,cut,received=_faces(comm,new)
    physical=_physical_after(comm,d,original,new,adj,commits,orig_meta["global_physical_faces"])
    npoints=_global_ids(comm,node["node_ids"]);ncells=_global_ids(comm,new["cell_ids"]);nfaces=_global_ids(comm,physical[:,0])
    if (npoints!=orig_meta["global_nodes"]+retained or
        ncells!=orig_meta["global_cells"]+int(comm.allreduce(len(commits),op=MPI.SUM)) or
        int(comm.allreduce(len(midpoints),op=MPI.SUM))!=retained):
        raise ValueError("inverse edge-star topology counts differ")
    flat=adj.reshape(-1,3);ghost=np.unique(flat[(flat[:,1]>=0)&(flat[:,1]!=comm.rank),:2],axis=0)
    arrays={**node,"cell_ids":new["cell_ids"],"cells":new["cells"],"regions":new["regions"],
            "anatomy":new["anatomy"],"adjacency":adj,"physical_faces":physical,
            "ghost_ids":ghost[:,0],"ghost_ranks":ghost[:,1]}
    material={}
    for tag in (10,20):
        before=float(comm.allreduce(float(volumes[r==tag].sum()),op=MPI.SUM))
        after=float(comm.allreduce(float(vol[new["regions"]==tag].sum()),op=MPI.SUM))
        if not np.isclose(before,after,rtol=1e-12,atol=0):raise ValueError("coarsening changed material volume")
        material[str(tag)]={"before":before,"after":after}
    if not retained:
        # Complete inverse must restore *every* original array, including
        # face IDs, owner ordering, ghosts and exact coordinate values.
        phase(comm,lambda:_same(sorted(arrays),sorted(original),"original field schema differs"))
        def cyclic(rows):
            out=rows.copy();v=out[:,1:4]
            if len(v):v[:]=np.take_along_axis(v,(v.argmin(axis=1)[:,None]+np.arange(3))%3,axis=1)
            return out
        phase(comm,lambda:_same(cyclic(arrays["physical_faces"]),cyclic(original["physical_faces"]),"full inverse physical faces differ"))
        arrays["physical_faces"]=original["physical_faces"].copy()
        for key in arrays:phase(comm,lambda:_same(arrays[key],original[key],"full inverse differs: "+key))
    counts=comm.allgather({"owned_cells":len(parents),"owned_nodes":len(node["node_ids"]),
        "ghost_cells":len(ghost),"physical_faces":len(physical),"directory_face_records":received,"midpoints":len(midpoints)})
    result={**orig_meta,"global_cells":ncells,"global_nodes":npoints,"global_physical_faces":nfaces,
            "rank_counts":counts,"cut_faces":int(comm.allreduce(cut,op=MPI.SUM)),
            "method":"distributed-inverse-edge-star-v1","settings":cfg,
            "input_cells":orig_meta["global_cells"],"input_nodes":orig_meta["global_nodes"],
            "refined_cells":meta["global_cells"],"refined_nodes":meta["global_nodes"],
            "source_refined_mesh_sha256":rec["hdf5_sha256"],"source_refined_lineage_sha256":rec["lineage_sha256"],
            "accepted_edges":retained,"removed_edges":removed,"regional_volumes":material,
            "min_quality":float(comm.allreduce(float(quality.min()),op=MPI.MIN)),
            "full_original_restored":retained==0,
            "scope":"exact selected inverse of one verified bisection pass, geometry only; no field restriction"}
    return arrays,parents,midpoints,result


def export(comm,source,refined,destination,config,marking=None):
    from mpi4py import MPI
    source=Path(source).resolve();refined=Path(refined).resolve();dest=Path(destination).absolute()
    def prepare():
        if comm.rank==0:
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            if any(dest.resolve()==x or x in dest.resolve().parents or dest.resolve() in x.parents for x in (source,refined)):
                raise ValueError("output must be separate from input")
            dest.parent.mkdir(parents=True,exist_ok=True)
            return TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-coarsen-")
    temp=phase(comm,prepare);stage=Path(comm.bcast(temp.name if comm.rank==0 else None,root=0))
    try:
        start=time.perf_counter();a,p,m,meta=coarsen(comm,source,refined,config,marking)
        elapsed=comm.allreduce(time.perf_counter()-start,op=MPI.MAX)
        for write in (True,False):
            _file(comm,stage/"mesh.h5",a,meta,write);_lineage_file(comm,stage/"lineage.h5",p,m,meta,write)
        def publish():
            if comm.rank==0:
                if (_hash(source/"partition.json")!=meta["source_partition_sha256"] or
                    _hash(refined/"refinement.json")!=meta["settings"]["source_refinement_sha256"] or
                    _hash(refined/"mesh.h5")!=meta["source_refined_mesh_sha256"] or
                    _hash(refined/"lineage.h5")!=meta["source_refined_lineage_sha256"]):
                    raise ValueError("coarsening inputs changed")
                report={**meta,"driver":"mpio","coarsening_seconds":elapsed,
                        "hdf5_sha256":_hash(stage/"mesh.h5"),"lineage_sha256":_hash(stage/"lineage.h5")}
                _write_json(stage/"coarsening.json",report)
                if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
                stage.rename(dest);return report
        result=phase(comm,publish);return comm.bcast(result,root=0)
    finally:
        if temp is not None:temp.cleanup()


def verify(comm,source,refined,destination,config,marking=None):
    root=Path(destination)
    def receipt():
        if {p.name for p in root.iterdir()}!={"mesh.h5","lineage.h5","coarsening.json"}:
            raise ValueError("invalid coarsening artifact")
        report=load_json(root/"coarsening.json")
        if comm.rank==0 and (_hash(root/"mesh.h5")!=report["hdf5_sha256"] or
                            _hash(root/"lineage.h5")!=report["lineage_sha256"]):
            raise ValueError("coarsening checksum mismatch")
        return report
    report=phase(comm,receipt);a,p,m,meta=coarsen(comm,source,refined,config,marking)
    phase(comm,lambda:_same([report.get(k)==v for k,v in meta.items()],[True]*len(meta),"inverse receipt differs"))
    _file(comm,root/"mesh.h5",a,meta,False);_lineage_file(comm,root/"lineage.h5",p,m,meta,False)
    return report


def main(argv=None):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["export","check"]);p.add_argument("source",type=Path)
    p.add_argument("refined",type=Path);p.add_argument("destination",type=Path)
    p.add_argument("--settings",type=Path,required=True);p.add_argument("--marking",type=Path)
    a=p.parse_args(argv)
    try:
        cfg=phase(comm,lambda:load_json(a.settings))
        out=(export if a.action=="export" else verify)(comm,a.source,a.refined,a.destination,cfg,a.marking)
        if comm.rank==0:print(json.dumps(out,allow_nan=False),flush=True)
        return 0
    except Exception as exc:
        print(f"rank {comm.rank}: {exc}",file=sys.stderr,flush=True);comm.Abort(1);return 1


if __name__=="__main__":raise SystemExit(main())
