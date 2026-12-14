"""MOPT-34: weighted deterministic repartition candidates (no live migration)."""
import numpy as np

from .partition import _adjacency


def _validate(points, cells, cost, parts):
    x,t,w=map(np.asarray,(points,cells,cost))
    if (x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all()
            or t.ndim!=2 or t.shape[1]!=4 or t.dtype.kind not in "iu"
            or not len(t) or t.min()<0 or t.max()>=len(x)
            or w.shape!=(len(t),) or w.dtype.kind not in "iuf"
            or not np.isfinite(w).all() or np.any(w<=0)
            or not np.isfinite(w.sum()) or type(parts) is not int
            or not 1<=parts<=min(len(t),4096)):
        raise ValueError("invalid weighted partition inputs")
    return x,t,w.astype(float)


def weighted_rcb(points,cells,cost,parts):
    """Split by physical extent and nearest cumulative work to rank share."""
    x,t,w=_validate(points,cells,cost,parts)
    center=np.empty((len(t),3))
    for start in range(0,len(t),131072):
        end=min(start+131072,len(t))
        center[start:end]=x[t[start:end]].mean(axis=1)
    if not np.isfinite(center).all():
        raise ValueError("nonfinite cell centroids")
    owner=np.empty(len(t),dtype=np.int32)

    def divide(ids,lo,hi):
        ranks=hi-lo
        if ranks==1:
            owner[ids]=lo
            return
        left=ranks//2
        right=ranks-left
        axis=int(np.argmax(np.ptp(center[ids],axis=0)))
        ordered=ids[np.lexsort((ids,center[ids,axis]))]
        cumulative=np.r_[0.,np.cumsum(w[ordered])]
        target=cumulative[-1]*left/ranks
        k=int(np.searchsorted(cumulative,target))
        candidates={min(max(i,left),len(ids)-right) for i in (k-1,k)}
        split=min(candidates,key=lambda i:(abs(cumulative[i]-target),i))
        divide(ordered[:split],lo,lo+left)
        divide(ordered[split:],lo+left,hi)

    divide(np.arange(len(t)),0,parts)
    return owner


def evaluate(cells,cost,owner,parts):
    t,w,p=map(np.asarray,(cells,cost,owner))
    if (type(parts) is not int or not 1<=parts<=len(t)
            or t.ndim!=2 or t.shape[1]!=4 or t.dtype.kind not in "iu"
            or t.min()<0 or w.shape!=(len(t),) or w.dtype.kind not in "iuf"
            or not np.isfinite(w).all() or np.any(w<=0) or not np.isfinite(w.sum())
            or p.shape!=(len(t),) or p.dtype.kind not in "iu"
            or p.min()<0 or p.max()>=parts):
        raise ValueError("invalid partition evaluation inputs")
    p=p.astype(np.intp)
    counts=np.bincount(p,minlength=parts)
    if np.any(counts==0):
        raise ValueError("empty partition")
    work=np.bincount(p,weights=w,minlength=parts)
    left,right=_adjacency(t)
    cut=p[left]!=p[right]
    return {"cells":counts.tolist(),"work":work.tolist(),
            "imbalance":float(work.max()/work.mean()),
            "cut_faces":int(cut.sum()),"internal_faces":len(left)}


def propose(points,cells,cost,owner,parts,*,min_gain=.05,max_migration=.3,max_extra_cut=.2):
    """Compare a candidate with the existing ownership, never modify it."""
    for v in (min_gain,max_migration,max_extra_cut):
        if type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=1:
            raise ValueError("invalid repartition threshold")
    x,t,w=_validate(points,cells,cost,parts)
    old=np.asarray(owner)
    before=evaluate(t,w,old,parts)
    new=weighted_rcb(x,t,w,parts)
    # Rank-label permutation can itself cause artificial migration.
    # Greedy maximum overlap matching (not claimed globally optimal).
    overlap={}
    for a,b,v in zip(old,new,w):
        key=(int(a),int(b))
        overlap[key]=overlap.get(key,0.)+float(v)
    mapping={}
    used=set()
    for (a,b),weight in sorted(overlap.items(),key=lambda item:(-item[1],item[0])):
        if a not in used and b not in mapping:
            mapping[b]=a
            used.add(a)
    for b,a in zip(sorted(set(range(parts))-mapping.keys()),sorted(set(range(parts))-used)):
        mapping[b]=a
    new=np.array([mapping[i] for i in range(parts)],dtype=np.int32)[new]
    after=evaluate(t,w,new,parts)
    gain=1-after["imbalance"]/before["imbalance"]
    migration=float(np.count_nonzero(new!=old)/len(t))
    moved_work=float(w[new!=old].sum()/w.sum())
    reasons=[]
    if gain<min_gain:
        reasons.append("insufficient_imbalance_reduction")
    if max(migration,moved_work)>max_migration:
        reasons.append("migration_budget")
    if after["cut_faces"]>before["cut_faces"]+max_extra_cut*max(1,before["cut_faces"]):
        reasons.append("edge_cut_budget")
    return new,{"format":1,"before":before,"candidate":after,
                "relative_imbalance_gain":gain,"migrated_cell_fraction":migration,
                "migrated_work_fraction":moved_work,"eligible":not reasons,
                "reasons":reasons,"live_migration":False}
