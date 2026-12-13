"""One-pass distributed conforming Tet4 edge-star bisection.

Owned cells and full edge incidence stay distributed. Canonical global edge
directories negotiate a disjoint set of complete stars; no rank gathers the
global mesh or all accepted edge identities. Existing exterior edges stay
locked. New cells retain their original owner, without repartitioning.
"""
from itertools import combinations
import argparse
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import _hash,_write_json
from .config import keys,load_json,number
from .distributed import (phase,exchange,_route,_groups,_faces,_nodes,_global_ids,
                          load_shard,reconstruct)
from .parallel_hdf5 import _file,_h5,_io,_offsets
from .quality import _OUTWARD,_metrics

EDGES=np.array(list(combinations(range(4),2)),dtype=np.int64)
FACE_EDGES=np.array(list(combinations(range(3),2)),dtype=np.int64)


def settings(cfg):
    keys(cfg,(),("edge_policy","max_edges","min_quality","max_rounds"))
    policy=cfg.get("edge_policy","interior");cap=cfg.get("max_edges",100000)
    floor=number(cfg.get("min_quality",.01),"min_quality")
    if policy not in ("interior","interface","both") or type(cap) is not int or not 1<=cap<=1000000 or floor>1:
        raise ValueError("invalid distributed refinement settings")
    rounds=cfg.get("max_rounds",1)
    if type(rounds) is not int or not 1<=rounds<=256:
        raise ValueError("max_rounds must be an integer in [1,256]")
    return {"edge_policy":policy,"max_edges":cap,"min_quality":floor,"max_rounds":rounds}


def _prefix(comm,n):
    from mpi4py import MPI
    offset=comm.exscan(int(n),op=MPI.SUM)
    return 0 if offset is None else int(offset)


def _coordinates(ids,xyz,query):
    order=np.argsort(ids);idx=np.searchsorted(ids[order],query)
    if np.any(idx>=len(ids)) or not np.array_equal(ids[order[idx]],query):
        raise ValueError("missing global node coordinates")
    return xyz[order[idx]]


def _face_edges(t,adj,region):
    """Return global edge keys on local exterior and material-interface faces."""
    face=t[:,_OUTWARD].reshape(-1,3)
    v=adj.reshape(-1,3);r=np.repeat(region,4)
    ext=face[v[:,0]==0];interface=face[(v[:,0]!=0)&(v[:,2]!=r)]
    return tuple({tuple(e) for e in np.sort(f[:,FACE_EDGES].reshape(-1,2),axis=1).tolist()}
                 for f in (ext,interface))


def _local_records(d,a,rank,marked,cfg):
    own=d["own"];t=d["cells"][own];cid=d["cell_ids"][own];r=d["regions"][own]
    p=_coordinates(d["node_ids"],d["points"],t)
    # All six edge incidences are routed, including cells that are unmarked.
    # Local child geometry checks are vectorized in blocks, before voting.
    ext,interface=_face_edges(t,a["adjacency"],r)
    parent_v,_=_metrics(p.reshape(-1,3),np.arange(4*len(t)).reshape(-1,4))
    pair=t[:,EDGES].reshape(-1,2);pair=np.sort(pair,axis=1)
    edge_bits=np.array([(int(tuple(e) in ext),int(tuple(e) in interface)) for e in pair],dtype=np.int64)
    good=np.zeros((len(t),6),dtype=np.int64);length=np.empty((len(t),6),dtype=np.float64)
    for begin in range(0,len(t),32768):
        end=min(begin+32768,len(t));xyz=p[begin:end]
        for k,(u,v) in enumerate(EDGES):
            middle=.5*xyz[:,u]+.5*xyz[:,v]
            length[begin:end,k]=np.sum((xyz[:,u]-xyz[:,v])**2,axis=1)
            x=xyz.copy();y=xyz.copy();x[:,v]=middle;y[:,u]=middle
            children=np.stack((x,y),axis=1).reshape(-1,4,3)
            try:
                vol,q=_metrics(children.reshape(-1,3),np.arange(4*len(children)).reshape(-1,4))
                good[begin:end,k]=(q.reshape(-1,2).min(axis=1)>=cfg["min_quality"])&np.isclose(
                    vol.reshape(-1,2).sum(axis=1),parent_v[begin:end],rtol=1e-12,atol=0)
            except ValueError:
                # Fail closed for this block's candidate direction. No
                # geometry or threshold relaxation to rescue a candidate.
                pass
    if not np.isfinite(length).all() or np.any(length<=0):
        raise ValueError("invalid candidate edge length")
    priority=np.array([marked.get(int(i),-1) if marked is not None else int(i) for i in cid],dtype=np.int64)
    # Full edge tuple, incident cell ID/rank/region, flags, quality, priority,
    # positive floating length bits (exact sortable int64 representation).
    rows=np.column_stack((pair,np.repeat(cid,6),np.full(len(pair),rank),np.repeat(r,6),
                          edge_bits,good.ravel(),np.repeat(priority,6),length.ravel().view(np.int64)))
    return rows,parent_v


def _negotiate(comm,rows,cfg,npoints):
    from mpi4py import MPI
    directory=exchange(comm,rows,_route(rows[:,:2],comm.size))
    def proposals():
        a,start,count=_groups(directory,2)
        candidates=[];stars={}
        for i,n in zip(start,count):
            q=a[i:i+n];edge=tuple(map(int,q[0,:2]))
            if len(np.unique(q[:,2]))!=n or len(np.unique(q[:,9]))!=1:
                raise ValueError("duplicate edge incidence or inconsistent length")
            if np.any(q[:,5]) or not np.all(q[:,7]):continue
            interface=bool(np.any(q[:,6]))
            labels=set(q[:,4])
            if interface:
                if labels!={10,20} or cfg["edge_policy"]=="interior":continue
            elif len(labels)!=1 or cfg["edge_policy"]=="interface":continue
            mark=q[q[:,8]>=0,8]
            if not len(mark):continue
            priority=int(mark.min());length=int(q[0,9])
            stars[edge]=q[:,2:4].copy()
            # cell, destination, edge tuple, global priority, length bits
            candidates.append(np.column_stack((q[:,2:4],q[:,:2],np.full(n,priority),np.full(n,length))))
        return (np.vstack(candidates) if candidates else np.empty((0,6),dtype=np.int64)),stars
    proposal,stars=phase(comm,proposals)
    local=exchange(comm,proposal,proposal[:,1])
    chosen=[];history=[];total=0
    # The active conflict graph remains on the original mesh. One cell
    # may participate in at most one accepted star across ALL rounds.
    # Each round removes every star touching a committed cell, including
    # its incidences on ranks that did not themselves accept a cell.
    # Nothing is geometrically modified until all voting rounds finish.
    for turn in range(cfg["max_rounds"]):
        active=int(comm.allreduce(len(stars),op=MPI.SUM))
        if not active or total==cfg["max_edges"]:break
        def votes():
            if not len(local):return np.empty((0,4),dtype=np.int64)
            ix=np.lexsort((local[:,3],local[:,2],-local[:,5],local[:,4],local[:,0]))
            a=local[ix];first=np.r_[True,a[1:,0]!=a[:-1,0]]
            return np.column_stack((a[first,2:4],a[first,0],a[first,1]))
        voted=phase(comm,votes)
        ballot=exchange(comm,voted,_route(voted[:,:2],comm.size))
        def unanimous():
            a,start,count=_groups(ballot,2);selected=[]
            for i,n in zip(start,count):
                q=a[i:i+n];edge=tuple(map(int,q[0,:2]))
                want=stars[edge]
                if n==len(want) and np.array_equal(q[:,2:][np.argsort(q[:,2])],want[np.argsort(want[:,0])]):
                    selected.append((edge,want))
            return selected
        selected=phase(comm,unanimous)
        offset=_prefix(comm,len(selected))
        selected=selected[:max(0,cfg["max_edges"]-total-offset)]
        accepted=int(comm.allreduce(len(selected),op=MPI.SUM))
        # A strict global priority has a globally best active edge, so a
        # nonempty graph cannot stall. Fail closed if this invariant breaks.
        if accepted<=0:raise ValueError("active edge conflict graph made no progress")
        chosen.extend(selected);total+=accepted
        cells=np.vstack([inc for _,inc in selected]) if selected else np.empty((0,2),dtype=np.int64)
        occupied=exchange(comm,cells,cells[:,1])
        def conflicts():
            if len(np.unique(occupied[:,0]))!=len(occupied):raise ValueError("conflicting accepted stars")
            mask=np.isin(local[:,0],occupied[:,0])
            return np.unique(local[mask,2:4],axis=0)
        blocked=phase(comm,conflicts)
        directory_blocked=exchange(comm,blocked,_route(blocked,comm.size))
        def remove():
            notices=[]
            for edge in np.unique(directory_blocked,axis=0).tolist():
                key=tuple(edge)
                if key not in stars:raise ValueError("unknown blocked edge")
                inc=stars.pop(key)
                notices.append(np.column_stack((inc,np.tile(edge,(len(inc),1)))))
            return np.vstack(notices) if notices else np.empty((0,4),dtype=np.int64)
        notices=phase(comm,remove)
        removed=exchange(comm,notices,notices[:,1])
        def prune():
            blocked_keys={(int(row[0]),int(row[2]),int(row[3])) for row in removed}
            keep=np.fromiter(((int(row[0]),int(row[2]),int(row[3])) not in blocked_keys
                              for row in local),dtype=bool,count=len(local))
            remaining=local[keep]
            if np.isin(remaining[:,0],occupied[:,0]).any():raise ValueError("occupied cell retains a proposal")
            return remaining
        local=phase(comm,prune)
        remaining=int(comm.allreduce(len(stars),op=MPI.SUM))
        if remaining>=active:raise ValueError("conflict graph did not shrink")
        history.append({"round":turn+1,"active_before":active,"accepted":accepted,
                        "removed":active-remaining,"active_after":remaining})
    # Preserve old one-round ranking/cap semantics by default. Numbering is
    # deterministic per layout; an uncapped choice is rank-count independent.
    offset=_prefix(comm,len(chosen))
    def commit():
        messages=[];cross=0;material=0
        for i,(edge,incident) in enumerate(chosen):
            mid=npoints+offset+i+1;owner=int(incident[:,1].min())
            cross+=len(np.unique(incident[:,1]))>1
            messages.append(np.column_stack((incident,np.tile(edge,(len(incident),1)),
                                np.full(len(incident),mid),np.full(len(incident),owner))))
        return (np.vstack(messages) if messages else np.empty((0,6),dtype=np.int64)),cross
    reply,cross=phase(comm,commit)
    commits=exchange(comm,reply,reply[:,1])
    return commits,total,int(comm.allreduce(cross,op=MPI.SUM)),len(directory),history


def _mutate(comm,d,a,commits,parent_v,npoints,ncells):
    from mpi4py import MPI
    own=d["own"];old=d["cells"][own];cid=d["cell_ids"][own];regions=d["regions"][own]
    def prepare():
        if len(np.unique(commits[:,0]))!=len(commits):
            raise ValueError("cell received multiple committed edge stars")
        replacements={int(row[0]):tuple(map(int,row[2:])) for row in commits}
        if not set(replacements)<=set(cid.tolist()):raise ValueError("unknown committed cell")
        new_nodes={};mid_owners={}
        for edge_u,edge_v,mid,owner in replacements.values():
            edge=np.array([edge_u,edge_v],dtype=np.int64)
            ends=_coordinates(d["node_ids"],d["points"],edge)
            xyz=.5*ends[0]+.5*ends[1]
            value=(edge_u,edge_v,owner,tuple(xyz))
            if mid in new_nodes and new_nodes[mid]!=value:raise ValueError("inconsistent midpoint identity")
            new_nodes[mid]=value
        return replacements,new_nodes
    replacements,new_nodes=phase(comm,prepare)
    split_count=len(replacements);off=_prefix(comm,split_count)
    def build():
        cells=[];ids=[];labels=[];parents=[];new_id=ncells+off+1
        for cell,ci,region in zip(old,cid,regions):
            ci=int(ci)
            if ci not in replacements:
                cells.append(cell);ids.append(ci);parents.append(ci);labels.append(region)
                continue
            u,v,mid,_=replacements[ci]
            if u not in cell or v not in cell:raise ValueError("committed edge absent from cell")
            x=cell.copy();y=cell.copy();x[x==v]=mid;y[y==u]=mid
            cells.extend((x,y));ids.extend((ci,new_id));parents.extend((ci,ci))
            labels.extend((region,region));new_id+=1
        ids=np.asarray(ids,dtype=np.int64);order=np.argsort(ids)
        cells=np.asarray(cells,dtype=np.int64).reshape(-1,4)[order]
        ids=ids[order];labels=np.asarray(labels,dtype=np.int64)[order];parents=np.asarray(parents,dtype=np.int64)[order]
        node_ids=np.unique(cells)
        points=np.empty((len(node_ids),3));node_ranks=np.empty(len(node_ids),dtype=np.int64)
        old_mask=node_ids<=npoints
        points[old_mask]=_coordinates(d["node_ids"],d["points"],node_ids[old_mask])
        lookup={int(n):int(r) for n,r in zip(d["node_ids"],d["node_ranks"])}
        node_ranks[old_mask]=[lookup[int(n)] for n in node_ids[old_mask]]
        for i in np.flatnonzero(~old_mask):
            u,v,rank,xyz=new_nodes[int(node_ids[i])];points[i]=xyz;node_ranks[i]=rank
        local=np.searchsorted(node_ids,cells)
        vol,q=_metrics(points,local)
        parent_idx=np.searchsorted(cid,parents)
        if not np.allclose(np.bincount(parent_idx,weights=vol,minlength=len(cid)),parent_v,rtol=1e-12,atol=0):
            raise ValueError("refinement parent volumes do not close")
        midpoint=np.asarray([(mid,u,v) for mid,(u,v,rank,_) in new_nodes.items() if rank==comm.rank],
                            dtype=np.int64).reshape(-1,3)
        midpoint=midpoint[np.argsort(midpoint[:,0])]
        return {"own":np.arange(len(ids)),"cells":cells,"cell_ids":ids,"regions":labels,
                "anatomy":np.zeros(len(ids),dtype=np.int64),
                "node_ids":node_ids,"points":points,"node_ranks":node_ranks,
                "node_incident":np.ones(len(node_ids),dtype=np.int64)},parents,midpoint,vol,q
    return phase(comm,build)


def _physical_after(comm,d,a,new,adj,commits,nfaces):
    """Reconstruct expected physical subdivisions and match actual new faces."""
    from mpi4py import MPI
    old_rows=a["physical_faces"]
    def expected():
        splits={int(row[0]):tuple(map(int,row[2:5])) for row in commits}
        out=[];extra=[]
        for row in old_rows:
            fid,x,y,z,tag,other,owner,neighbor,region=map(int,row)
            face=(x,y,z);split=splits.get(owner)
            if split is None or not {split[0],split[1]}<=set(face):
                out.append((fid,face,tag,other,region));continue
            if neighbor==0:raise ValueError("exterior face was split")
            u,v,mid=split
            f1=tuple(mid if k==v else k for k in face)
            f2=tuple(mid if k==u else k for k in face)
            out.append((fid,f1,tag,other,region));extra.append((f2,tag,other,region))
        return out,extra
    expected_rows,extra=phase(comm,expected)
    off=_prefix(comm,len(extra))
    expected_rows.extend((nfaces+off+i+1,*row) for i,row in enumerate(extra))
    def match():
        t=new["cells"];ids=new["cell_ids"];r=new["regions"]
        face=t[:,_OUTWARD].reshape(-1,3);neighbor=adj.reshape(-1,3)
        owner=np.repeat(ids,4);region=np.repeat(r,4)
        physical=(neighbor[:,0]==0)|((neighbor[:,0]>0)&(region<neighbor[:,2]))
        actual={tuple(sorted(f)):(tuple(f),int(i),int(n[0]),int(k))
                for f,i,n,k in zip(face[physical],owner[physical],neighbor[physical],region[physical])}
        def parity(f):
            x,y,z=f;return (x>y)^(y>z)^(x>z)
        result=[]
        for fid,f,tag,other,region in expected_rows:
            key=tuple(sorted(f))
            if key not in actual:raise ValueError("expected protected/child face missing")
            q,i,j,k=actual.pop(key)
            if k!=region or parity(q)!=parity(f) or (j==0)!=(other==0):
                raise ValueError("refinement changed physical face orientation/region")
            result.append((fid,*q,tag,other,i,j,k))
        if actual:raise ValueError("unexpected physical face after refinement")
        rows=np.asarray(result,dtype=np.int64).reshape(-1,9)
        return rows[np.argsort(rows[:,0])]
    return phase(comm,match)


def refine(comm,source,config,marking=None):
    """Return distributed owned arrays, independent lineage and scalar receipts."""
    from mpi4py import MPI
    cfg=settings(config)
    a,meta=reconstruct(comm,source)
    d=phase(comm,lambda:load_shard(source,comm.rank,comm.size))
    if d["receipt_sha256"]!=meta["source_partition_sha256"] or meta["has_anatomy"]:
        raise ValueError("distributed refinement v1 requires unchanged pure unlabeled Tet4 shards")
    def marks():
        if marking is None:return None
        rec=load_json(marking)
        if rec["source_manifest_sha256"]!=meta["source_manifest_sha256"]:
            raise ValueError("marking receipt source differs")
        ids=rec["marked_cell_ids"]
        if any(type(i) is not int or not 1<=i<=meta["global_cells"] for i in ids) or len(set(ids))!=len(ids):
            raise ValueError("invalid distributed marked cell identities")
        return {i:k for k,i in enumerate(ids)}
    marked=phase(comm,marks)
    mark_hash=phase(comm,lambda:_hash(Path(marking)) if marking is not None else None)
    if len(set(comm.allgather(mark_hash)))!=1:raise ValueError("marking differs across ranks")
    rows,parent_v=phase(comm,lambda:_local_records(d,a,comm.rank,marked,cfg))
    commit,total,cross,received,rounds=_negotiate(comm,rows,cfg,meta["global_nodes"])
    new,parents,midpoints,vol,quality=_mutate(comm,d,a,commit,parent_v,meta["global_nodes"],meta["global_cells"])
    node=_nodes(comm,new)
    npoints=_global_ids(comm,node["node_ids"]);ncells=_global_ids(comm,new["cell_ids"])
    if npoints!=meta["global_nodes"]+total or ncells!=meta["global_cells"]+int(comm.allreduce(len(commit),op=MPI.SUM)):
        raise ValueError("global refinement counts differ from committed edge stars")
    # Reject duplicate coordinates even when different edge directories
    # independently generated the same midpoint; no silent node merging.
    xyz=node["coordinates"].copy();xyz[xyz==0]=0.
    bits=xyz.view(np.int64)
    got=exchange(comm,np.column_stack((bits,node["node_ids"])),_route(bits,comm.size))
    def unique_coordinates():
        _,_,count=_groups(got,3)
        if np.any(count!=1):raise ValueError("refinement generated duplicate coordinates")
    phase(comm,unique_coordinates)
    adj,cut,face_records=_faces(comm,new)
    physical=_physical_after(comm,d,a,new,adj,commit,meta["global_physical_faces"])
    nfaces=_global_ids(comm,physical[:,0])
    flat=adj.reshape(-1,3);ghost=np.unique(flat[(flat[:,1]>=0)&(flat[:,1]!=comm.rank),:2],axis=0)
    arrays={**node,"cell_ids":new["cell_ids"],"cells":new["cells"],"regions":new["regions"],
            "anatomy":new["anatomy"],"adjacency":adj,"physical_faces":physical,
            "ghost_ids":ghost[:,0],"ghost_ranks":ghost[:,1]}
    original_regions=d["regions"][d["own"]]
    volumes={}
    for region in (10,20):
        before=float(comm.allreduce(float(parent_v[original_regions==region].sum()),op=MPI.SUM))
        after=float(comm.allreduce(float(vol[new["regions"]==region].sum()),op=MPI.SUM))
        if not np.isclose(before,after,rtol=1e-12,atol=0):raise ValueError("global regional volume changed")
        volumes[str(region)]={"before":before,"after":after}
    rank_counts=comm.allgather({"owned_cells":len(parents),"owned_nodes":len(node["node_ids"]),
        "ghost_cells":len(ghost),"physical_faces":len(physical),"directory_face_records":face_records,
        "directory_edge_records":received,"midpoints":len(midpoints)})
    report={**meta,"global_cells":ncells,"global_nodes":npoints,"global_physical_faces":nfaces,
        "cut_faces":int(comm.allreduce(cut,op=MPI.SUM)),"rank_counts":rank_counts,
        "method":"distributed-unanimous-edge-star-v1","settings":cfg,"marking_sha256":mark_hash,
        "input_cells":meta["global_cells"],"input_nodes":meta["global_nodes"],
        "accepted_edges":total,"cross_rank_edges":cross,"negotiation_rounds":rounds,
        "regional_volumes":volumes,"min_quality":float(comm.allreduce(float(quality.min()),op=MPI.MIN)),
        "scope":"one topology mutation after disjoint-star elections on original partition, no repartition or native solver format"}
    return arrays,parents,midpoints,report


def _lineage_file(comm,path,parents,midpoints,meta,write):
    h5=_h5(comm)
    offsets={"parent_cell_ids":_offsets(meta,"cells"),
             "midpoint_edges":np.r_[0,np.cumsum([r["midpoints"] for r in meta["rank_counts"]],dtype=np.int64)]}
    with h5.File(path,"w" if write else "r",driver="mpio",comm=comm) as f:
        for key,arr in (("parent_cell_ids",parents),("midpoint_edges",midpoints)):
            off=offsets[key];shape=(int(off[-1]),)+arr.shape[1:]
            if write:
                d=f.create_dataset(key,shape=shape,dtype=np.int64)
                _io(h5,d,int(off[comm.rank]),arr,True)
                o=f.create_dataset(key+"_offsets",shape=off.shape,dtype=np.int64)
                _io(h5,o,0,off if comm.rank==0 else off[:0],True)
            else:
                d=f[key]
                def check():
                    if d.shape!=shape or d.dtype!=np.dtype(np.int64) or not np.array_equal(f[key+"_offsets"][:],off):
                        raise ValueError("lineage shape or offsets differ")
                phase(comm,check)
                got=_io(h5,d,int(off[comm.rank]),np.empty_like(arr),False)
                phase(comm,lambda:_equal(got,arr))
        if write:f.flush()


def _equal(a,b):
    if not np.array_equal(a,b):raise ValueError("distributed lineage readback differs")


def export(comm,source,destination,config,marking=None):
    from mpi4py import MPI
    source=Path(source).resolve();dest=Path(destination).absolute()
    _h5(comm)
    def setup():
        if comm.rank==0:
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            if source==dest.resolve() or source in dest.resolve().parents or dest.resolve() in source.parents:
                raise ValueError("output must be separate from source")
            dest.parent.mkdir(parents=True,exist_ok=True)
            return TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-dist-refine-")
    temporary=phase(comm,setup)
    stage=Path(comm.bcast(temporary.name if comm.rank==0 else None,root=0))
    try:
        start=time.perf_counter()
        arrays,parent,mids,meta=refine(comm,source,config,marking)
        elapsed=comm.allreduce(time.perf_counter()-start,op=MPI.MAX)
        for write in (True,False):
            _file(comm,stage/"mesh.h5",arrays,meta,write)
            _lineage_file(comm,stage/"lineage.h5",parent,mids,meta,write)
        def publish():
            if comm.rank==0:
                if _hash(source/"partition.json")!=meta["source_partition_sha256"]:
                    raise ValueError("source partition changed")
                report={**meta,"refinement_seconds":elapsed,"driver":"mpio",
                    "hdf5_sha256":_hash(stage/"mesh.h5"),"lineage_sha256":_hash(stage/"lineage.h5")}
                _write_json(stage/"refinement.json",report)
                if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
                stage.rename(dest);return report
        result=phase(comm,publish)
        return comm.bcast(result,root=0)
    finally:
        if temporary is not None:temporary.cleanup()


def verify(comm,source,destination,config,marking=None):
    root=Path(destination)
    def receipt():
        if set(p.name for p in root.iterdir())!={"mesh.h5","lineage.h5","refinement.json"}:
            raise ValueError("unexpected refinement files")
        r=load_json(root/"refinement.json")
        if comm.rank==0 and (_hash(root/"mesh.h5")!=r["hdf5_sha256"] or _hash(root/"lineage.h5")!=r["lineage_sha256"]):
            raise ValueError("distributed refinement checksum mismatch")
        return r
    report=phase(comm,receipt)
    a,p,m,meta=refine(comm,source,config,marking)
    phase(comm,lambda:_equal(np.array([report[k]==v for k,v in meta.items()]),np.ones(len(meta),dtype=bool)))
    _file(comm,root/"mesh.h5",a,meta,False);_lineage_file(comm,root/"lineage.h5",p,m,meta,False)
    return report


def main(argv=None):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["export","check"])
    ap.add_argument("source",type=Path);ap.add_argument("destination",type=Path)
    ap.add_argument("--settings",type=Path,required=True);ap.add_argument("--marking",type=Path)
    a=ap.parse_args(argv)
    try:
        cfg=phase(comm,lambda:load_json(a.settings))
        result=(export if a.action=="export" else verify)(comm,a.source,a.destination,cfg,a.marking)
        if comm.rank==0:print(json.dumps(result,allow_nan=False),flush=True)
        return 0
    except Exception as exc:
        print(f"rank {comm.rank}: {exc}",file=sys.stderr,flush=True);comm.Abort(1);return 1


if __name__=="__main__":raise SystemExit(main())
