"""Distributed exact Tet4 topology reconstruction from checked RCB shards.

Each MPI rank loads only its own existing partition files. Hash routing
assigns canonical faces/nodes to distributed directories, not to a central
rank. The initial RCB partition itself remains a serial preparation step.
Global IDs in this module are one-based; local face slots are zero-based.
"""
from pathlib import Path
import numpy as np

from .bundle import _hash,_read
from .config import load_json
from .quality import _OUTWARD,_metrics


def phase(comm,fn):
    """Report rank-local failures collectively before another MPI phase."""
    value=None;error=None
    try:
        value=fn()
    except Exception as exc:
        error=f"rank {comm.rank}: {type(exc).__name__}: {exc}"
    errors=[x for x in comm.allgather(error) if x is not None]
    if errors:raise ValueError("; ".join(errors))
    return value


def _route(keys,size):
    keys=np.asarray(keys,dtype=np.uint64)
    if keys.ndim==1:keys=keys[:,None]
    # Routing hash is not an equality test. Full IDs remain in every record.
    h=np.zeros(len(keys),dtype=np.uint64)
    for i in range(keys.shape[1]):
        z=keys[:,i]+np.uint64(0x9e3779b97f4a7c15+i)
        z=(z^(z>>30))*np.uint64(0xbf58476d1ce4e5b9)
        z=(z^(z>>27))*np.uint64(0x94d049bb133111eb)
        h^=z^(z>>31)
        h=(h<<17)|(h>>47)
    return (h%np.uint64(size)).astype(np.int32)


def exchange(comm,rows,dest):
    """Typed int64 Alltoallv; fail rather than truncate MPI count limits."""
    from mpi4py import MPI
    def prepare():
        a=np.ascontiguousarray(rows,dtype=np.int64)
        d=np.asarray(dest)
        if a.ndim!=2 or d.shape!=(len(a),) or np.any(d<0) or np.any(d>=comm.size):
            raise ValueError("invalid exchange rows or routes")
        order=np.argsort(d,kind="stable")
        counts=np.bincount(d,minlength=comm.size).astype(np.int64)*a.shape[1]
        return np.ascontiguousarray(a[order]),counts
    send,sc=phase(comm,prepare)
    widths=comm.allgather(send.shape[1])
    if len(set(widths))!=1:raise ValueError("exchange record widths differ")
    width=widths[0]
    rc=np.empty_like(sc)
    comm.Alltoall([sc,MPI.INT64_T],[rc,MPI.INT64_T])
    def allocate():
        limit=np.iinfo(np.int32).max
        if (int(sc.sum())>limit or int(rc.sum())>limit or
                np.any(rc%width) or np.any(rc<0)):
            raise ValueError("MPI exchange exceeds one Alltoallv count range")
        sd=np.r_[0,np.cumsum(sc[:-1])].astype(np.int32)
        rd=np.r_[0,np.cumsum(rc[:-1])].astype(np.int32)
        return np.empty(int(rc.sum())//width*width,dtype=np.int64),sd,rd
    receive,sd,rd=phase(comm,allocate)
    comm.Alltoallv([send.ravel(),sc.astype(np.int32),sd,MPI.INT64_T],
                   [receive,rc.astype(np.int32),rd,MPI.INT64_T])
    return receive.reshape(-1,width)


def _groups(rows,width):
    order=np.lexsort(rows[:,:width].T[::-1])
    a=rows[order]
    if not len(a):return a,np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64)
    starts=np.r_[0,np.flatnonzero(np.any(a[1:,:width]!=a[:-1,:width],axis=1))+1]
    return a,starts,np.diff(np.r_[starts,len(a)])


def _int(value,shape,name):
    a=np.asarray(value)
    if a.shape!=shape or a.dtype.kind not in "iu":
        raise ValueError("invalid shard "+name)
    if a.dtype.kind=="u" and a.size and int(a.max())>np.iinfo(np.int64).max:
        raise ValueError("shard integer overflow "+name)
    return a.astype(np.int64,copy=False)


def load_shard(directory,rank,size):
    root=Path(directory)
    receipt=load_json(root/"partition.json")
    if (receipt.get("format")!=1 or receipt.get("method")!="rcb" or receipt.get("parts")!=size
            or receipt.get("ghost_layers")!=1 or set(receipt.get("ranks",{}))!={str(i) for i in range(size)}
            or {p.name for p in root.iterdir()}!=set(receipt["sha256"])|{"partition.json"}):
        raise ValueError("input must be a complete matching RCB partition")
    def read(suffix,required):
        name=f"rank-{rank:04d}-{suffix}.vtu"
        if name not in receipt["sha256"]:
            if required:raise ValueError("missing shard "+name)
            return None
        path=root/name
        if path.is_symlink() or _hash(path)!=receipt["sha256"][name]:
            raise ValueError("shard checksum mismatch "+name)
        return _read(path)
    m=read("volume",True)
    if [c.type for c in m.cells]!=["tetra"]:raise ValueError("expected a Tet4 volume shard")
    p=np.asarray(m.points,dtype=np.float64);t=m.cells[0].data
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or not len(t):
        raise ValueError("invalid shard coordinates")
    t=_int(t,(len(t),4),"connectivity")
    if t.min()<0 or t.max()>=len(p):raise ValueError("invalid local connectivity")
    n=len(p);k=len(t)
    gids=_int(m.point_data["GlobalNodeID"],(n,),"node IDs")
    nr=_int(m.point_data["OwnerRank"],(n,),"node owners")
    cid=_int(m.cell_data["GlobalCellID"][0],(k,),"cell IDs")
    cr=_int(m.cell_data["OwnerRank"][0],(k,),"cell owners")
    ghost=_int(m.cell_data["vtkGhostType"][0],(k,),"ghost flags")
    region=_int(m.cell_data["RegionID"][0],(k,),"regions")
    has_anatomy="AnatomyID" in m.cell_data
    anatomy=_int(m.cell_data["AnatomyID"][0],(k,),"anatomy") if has_anatomy else np.zeros(k,dtype=np.int64)
    if (np.any(gids<=0) or np.any(cid<=0) or len(np.unique(gids))!=n or len(np.unique(cid))!=k
            or np.any(nr<0) or np.any(nr>=size) or np.any(cr<0) or np.any(cr>=size)
            or not np.array_equal(ghost,(cr!=rank).astype(np.int64)) or not np.isin(region,[10,20]).all()):
        raise ValueError("invalid global ID, ownership or region")
    if has_anatomy and (not np.isin(anatomy,[1,2,3,4,5]).all()
                        or not np.array_equal(np.isin(anatomy,[1,2,5]),region==10)):
        raise ValueError("invalid anatomical label")
    own=np.flatnonzero(cr==rank);g=np.flatnonzero(cr!=rank)
    own=own[np.argsort(cid[own])];g=g[np.argsort(cid[g])]
    if not len(own) or len(np.unique(t.ravel()))!=n:
        raise ValueError("empty owned partition or orphan local point")
    _metrics(p,t)
    used=np.zeros(n,dtype=np.int64);used[t[own].ravel()]=1
    if np.any((nr==rank)&(used==0)):
        raise ValueError("node owner has no incident owned cell")
    info=receipt["ranks"][str(rank)]
    if any(info[key]!=value for key,value in (("owned_cells",len(own)),("ghost_cells",len(g)),
            ("points",n),("owned_points",int(np.count_nonzero(nr==rank))))):
        raise ValueError("rank counts differ from manifest")
    b=read("boundary",bool(info["physical_faces"]))
    # Boundary records: face ID, oriented nodes, tag, other side, owner cell,
    # neighbor cell (zero on exterior), owner region. Coordinate check by ID.
    boundary=np.empty((0,9),dtype=np.int64)
    if b is not None:
        if [c.type for c in b.cells]!=["triangle"]:raise ValueError("invalid boundary block")
        f=b.cells[0].data;f=_int(f,(len(f),3),"boundary connectivity")
        if len(f)!=info["physical_faces"] or (len(f) and (f.min()<0 or f.max()>=len(b.points))):
            raise ValueError("boundary face count or index mismatch")
        bn=_int(b.point_data["GlobalNodeID"],(len(b.points),),"boundary node ID")
        br=_int(b.point_data["OwnerRank"],(len(b.points),),"boundary node owner")
        node_order=np.argsort(gids);pos=np.searchsorted(gids[node_order],bn)
        if np.any(pos>=len(gids)):raise ValueError("unknown boundary node")
        loc=node_order[pos]
        if not np.array_equal(gids[loc],bn) or not np.array_equal(nr[loc],br) or not np.array_equal(p[loc],b.points):
            raise ValueError("boundary node data mismatch")
        cols=[_int(b.cell_data[k][0],(len(f),),k) for k in
              ("GlobalFaceID","BoundaryID","OtherSideID","OwnerCellID","NeighborCellID","OwnerRegion")]
        boundary=np.column_stack((cols[0],bn[f],*cols[1:]))
        if np.any(boundary[:,0]<=0) or len(np.unique(boundary[:,0]))!=len(boundary):
            raise ValueError("invalid physical face IDs")
    elif info["physical_faces"]:
        raise ValueError("missing physical boundary data")
    return {"receipt":receipt,"receipt_sha256":_hash(root/"partition.json"),
            "points":p,"node_ids":gids,"node_ranks":nr,"node_incident":used,
            "cell_ids":cid,"cell_ranks":cr,"regions":region,"anatomy":anatomy,
            "has_anatomy":has_anatomy,"cells":gids[t],"own":own,"ghost":g,"boundary":boundary}


def _global_ids(comm,ids):
    """Check exactly-once dense global ID coverage without gathering IDs."""
    from mpi4py import MPI
    ids=np.asarray(ids,dtype=np.int64)
    received=exchange(comm,ids[:,None],_route(ids,comm.size)).ravel()
    phase(comm,lambda: _unique(received))
    count=comm.allreduce(len(ids),op=MPI.SUM)
    high=comm.allreduce(int(ids.max()) if len(ids) else 0,op=MPI.MAX)
    low=comm.allreduce(int(ids.min()) if len(ids) else np.iinfo(np.int64).max,op=MPI.MIN)
    if count<1 or low!=1 or high!=count:raise ValueError("global IDs must be dense 1..N")
    return int(count)


def _unique(ids):
    if len(np.unique(ids))!=len(ids):raise ValueError("duplicate globally owned ID")


def _nodes(comm,d):
    ids=d["node_ids"];p=d["points"];r=d["node_ranks"]
    # Compare coordinates bitwise (normalizing signed zero).
    q=p.copy();q[q==0]=0.
    rows=np.column_stack((ids,np.full(len(ids),comm.rank),r,d["node_incident"],
                          q.view(np.int64)))
    got=exchange(comm,rows,_route(ids,comm.size))
    def validate():
        a,start,count=_groups(got,1)
        if not len(start):return
        for col in (2,4,5,6):
            if np.any(np.minimum.reduceat(a[:,col],start)!=np.maximum.reduceat(a[:,col],start)):
                raise ValueError("shared node coordinates or declared owner differ")
        participating=np.where(a[:,3]==1,a[:,1],comm.size)
        owner=np.minimum.reduceat(participating,start)
        if np.any(owner!=a[start,2]) or np.any(owner>=comm.size):
            raise ValueError("shared node owner is not minimum incident cell rank")
        if np.any(np.add.reduceat((a[:,1]==a[:,2]).astype(np.int64),start)!=1):
            raise ValueError("shared node must have exactly one owner record")
    phase(comm,validate)
    loc=np.flatnonzero(r==comm.rank);loc=loc[np.argsort(ids[loc])]
    return {"node_ids":ids[loc],"coordinates":p[loc]}


def _ghosts(comm,d):
    own=d["own"];g=d["ghost"]
    rows=np.column_stack((d["cell_ids"][g],d["cell_ranks"][g],d["regions"][g],
                          d["anatomy"][g],d["cells"][g]))
    got=exchange(comm,rows,d["cell_ranks"][g])
    def validate():
        ids=d["cell_ids"][own];pos=np.searchsorted(ids,got[:,0])
        if np.any(pos>=len(ids)):raise ValueError("ghost references absent owned cell")
        i=own[pos]
        actual=np.column_stack((d["cell_ids"][i],d["cell_ranks"][i],d["regions"][i],
                               d["anatomy"][i],d["cells"][i]))
        if not np.array_equal(actual,got):
            raise ValueError("ghost connectivity, region or owner differs")
    phase(comm,validate)


def _faces(comm,d):
    own=d["own"];t=d["cells"][own]
    oriented=t[:,_OUTWARD].reshape(-1,3)
    canonical=np.sort(oriented,axis=1)
    x,y,z=oriented.T
    parity=((x>y)^(y>z)^(x>z)).astype(np.int64)
    rows=np.column_stack((canonical,np.repeat(d["cell_ids"][own],4),np.full(len(oriented),comm.rank),
                          np.tile(np.arange(4),len(own)),np.repeat(d["regions"][own],4),parity))
    got=exchange(comm,rows,_route(canonical,comm.size))
    def pair():
        a,start,count=_groups(got,3)
        if np.any(count>2):raise ValueError("non-manifold face across ranks")
        single=start[count==1];left=start[count==2];right=left+1
        if np.any(a[left,7]==a[right,7]):raise ValueError("inconsistent shared-face orientation")
        if np.any(a[left,3]==a[right,3]):raise ValueError("face paired to same cell")
        ext=np.column_stack((a[single,3],a[single,4],a[single,5],
                             np.zeros((len(single),1),dtype=np.int64),
                             np.full((len(single),1),-1,dtype=np.int64),
                             np.zeros((len(single),1),dtype=np.int64)))
        lr=np.column_stack((a[left,3:6],a[right,3],a[right,4],a[right,6]))
        rl=np.column_stack((a[right,3:6],a[left,3],a[left,4],a[left,6]))
        reply=np.vstack((ext,lr,rl))
        return reply,int(np.count_nonzero(a[left,4]!=a[right,4])),len(got)
    replies,cuts,received_count=phase(comm,pair)
    local=exchange(comm,replies,replies[:,1])
    def reorder():
        a=local[np.lexsort((local[:,2],local[:,0]))]
        if (len(a)!=4*len(own) or not np.array_equal(a[:,0],np.repeat(d["cell_ids"][own],4))
                or not np.array_equal(a[:,2],np.tile(np.arange(4),len(own)))):
            raise ValueError("incomplete returned face adjacency")
        return a[:,3:].reshape(len(own),4,3)
    return phase(comm,reorder),cuts,received_count


def _physical(d,rank,adj):
    own=d["own"];t=d["cells"][own];regions=d["regions"][own]
    o=t[:,_OUTWARD].reshape(-1,3)
    owner=np.repeat(d["cell_ids"][own],4);reg=np.repeat(regions,4)
    flat=adj.reshape(-1,3)
    is_physical=(flat[:,0]==0)|(flat[:,2]!=reg)
    expected={}
    for i in np.flatnonzero(is_physical):
        key=tuple(sorted(o[i]))
        # On same-rank material interfaces, use lower-region owner once.
        if key in expected and reg[i]>expected[key][2]:continue
        expected[key]=(int(owner[i]),int(flat[i,0]),int(reg[i]),tuple(o[i]),int(flat[i,2]))
    boundary=d["boundary"];published=[];seen=set()
    def parity(f):
        a,b,c=f;return (a>b)^(b>c)^(a>c)
    for row in boundary:
        fid,x,y,z,tag,other,oc,nc,oreg=map(int,row)
        key=tuple(sorted((x,y,z)))
        if key in seen or key not in expected:raise ValueError("unexpected physical shard face")
        seen.add(key)
        a,b,r,f,nr=expected[key]
        if b==0:
            valid=(oc==a and nc==0 and oreg==r and other==0 and parity((x,y,z))==parity(f)
                   and (tag in (1,2,3) or tag>=100 if r==10 else tag in (11,12,14)))
        elif r<nr:
            valid=(oc==a and nc==b and oreg==r and tag==3 and other==13 and parity((x,y,z))==parity(f))
        else:
            valid=(oc==b and nc==a and oreg==nr and tag==3 and other==13 and parity((x,y,z))!=parity(f))
        if not valid:raise ValueError("physical face ownership, tag or orientation differs")
        # Publish each physical face exactly once, on its canonical owner.
        if oc==a:published.append(row)
    if seen!=set(expected):raise ValueError("missing physical shard faces")
    result=np.asarray(published,dtype=np.int64).reshape(-1,9)
    if len(result):result=result[np.argsort(result[:,0])]
    return result


def reconstruct(comm,directory):
    """Reconstruct rank-local owned mesh plus adjacency; no global gather."""
    from mpi4py import MPI
    d=phase(comm,lambda:load_shard(directory,comm.rank,comm.size))
    if len(set(comm.allgather(d["receipt_sha256"])))!=1 or len(set(comm.allgather(d["has_anatomy"])))!=1:
        raise ValueError("ranks loaded inconsistent partition metadata")
    own=d["own"];g=d["ghost"]
    total_cells=_global_ids(comm,d["cell_ids"][own])
    nodes=_nodes(comm,d)
    total_nodes=_global_ids(comm,nodes["node_ids"])
    _ghosts(comm,d)
    adj,local_cut,received=_faces(comm,d)
    cuts=comm.allreduce(local_cut,op=MPI.SUM)
    if cuts!=d["receipt"]["cut_faces"]:raise ValueError("cut face count differs from partition")
    def ghost_set():
        cross=adj[:,:,1]>=0
        cross&=adj[:,:,1]!=comm.rank
        found=np.unique(adj[cross,:2],axis=0)
        expected=np.column_stack((d["cell_ids"][g],d["cell_ranks"][g]))
        if not np.array_equal(found,expected):raise ValueError("face ghost set differs from reconstructed adjacency")
    phase(comm,ghost_set)
    # Cross-interface duplicate records must agree on the global face ID
    # and tag/owner data, not just the face tuple and local adjacency.
    all_faces=d["boundary"].copy()
    xyz=all_faces[:,1:4]
    if len(xyz):
        xyz[:]=np.take_along_axis(xyz,(xyz.argmin(axis=1)[:,None]+np.arange(3))%3,axis=1)
    routed=exchange(comm,all_faces,_route(np.sort(xyz,axis=1),comm.size))
    def check_duplicate_physical():
        if not len(routed):return
        keys=np.sort(routed[:,1:4],axis=1)
        a,start,count=_groups(np.column_stack((keys,routed)),3)
        if np.any(count>2):raise ValueError("physical face duplicated on too many ranks")
        left=start[count==2]
        if not np.array_equal(a[left,3:],a[left+1,3:]):
            raise ValueError("cross-rank physical face records differ")
    phase(comm,check_duplicate_physical)
    boundary=phase(comm,lambda:_physical(d,comm.rank,adj))
    total_faces=_global_ids(comm,boundary[:,0])
    volume={"cell_ids":d["cell_ids"][own],"cells":d["cells"][own],
            "regions":d["regions"][own],"anatomy":d["anatomy"][own],
            "adjacency":adj}
    ghosts={"ghost_ids":d["cell_ids"][g],"ghost_ranks":d["cell_ranks"][g]}
    counts=comm.allgather({"owned_cells":len(own),"owned_nodes":len(nodes["node_ids"]),
                           "ghost_cells":len(g),"physical_faces":len(boundary),
                           "directory_face_records":received})
    return {**nodes,**volume,**ghosts,"physical_faces":boundary}, {
        "format":1,"parts":comm.size,"source_partition_sha256":d["receipt_sha256"],
        "source_manifest_sha256":d["receipt"]["source_manifest_sha256"],
        "global_cells":total_cells,"global_nodes":total_nodes,"global_physical_faces":total_faces,
        "cut_faces":int(cuts),"has_anatomy":d["has_anatomy"],"rank_counts":counts}
