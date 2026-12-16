"""Globally conforming, protected-surface edge-star bisection.

Shared-memory workers evaluate independent stars. One coordinator assigns
global midpoints, so a star crossing RCB ownership partitions is never split
on one side only. This is not distributed-memory remeshing.
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import numpy as np

from .quality import analyze, _metrics

EDGES=np.array(list(combinations(range(4),2)))


def settings(cfg):
    from .config import keys, number
    keys(cfg,(),("max_edges","min_quality","parts","workers","edge_policy"))
    n=cfg.get("max_edges",1000);parts=cfg.get("parts",1);workers=cfg.get("workers",1)
    floor=number(cfg.get("min_quality",.01),"min_quality")
    if (type(n) is not int or not 1<=n<=100000 or type(parts) is not int or not 1<=parts<=4096
            or type(workers) is not int or not 1<=workers<=32 or floor>1):
        raise ValueError("invalid edge-star refinement controls")
    policy=cfg.get("edge_policy","interior")
    if policy not in ("interior","interface","both"):
        raise ValueError("edge_policy must be interior, interface or both")
    return {"max_edges":n,"min_quality":floor,"parts":parts,"workers":workers,"edge_policy":policy}


def _children(cells,edge,mid):
    u,v=edge
    a=cells.copy();b=cells.copy()
    a[a==v]=mid
    b[b==u]=mid
    return np.stack((a,b),axis=1).reshape(-1,4)


def evaluate_star(task):
    """Pure local task, suitable for a thread or a remote MPI worker."""
    edge,ids,xyz,local,local_edge,middle,parent_volumes,floor=task
    children=_children(local,local_edge,len(xyz))
    try:
        volumes,quality=_metrics(np.vstack((xyz,middle)),children)
    except ValueError:
        return None
    if quality.min()<floor or not np.allclose(volumes.reshape(-1,2).sum(axis=1),
                                parent_volumes,rtol=1e-12,atol=0):
        return None
    return edge,ids,middle


def edge_sets(analysis):
    """Physical exterior and material-interface edge identities."""
    exterior={tuple(sorted(e)) for f in analysis.faces[analysis.neighbors<0].tolist()
              for e in combinations(f,2)}
    interface={tuple(sorted(e)) for f in analysis.faces[analysis.neighbors>=0].tolist()
               for e in combinations(f,2)}
    return exterior,interface


def eligible(edge,exterior,interface,policy):
    if edge in exterior:return False
    if edge in interface:return policy in ("interface","both")
    return policy in ("interior","both")


def refine(points,cells,regions,marked,config,*,evaluator=None,rank_edges=None,
           check_before_reserving=False):
    p=settings(config);a=analyze(points,cells,regions)
    if len(cells)>1000000:
        raise ValueError("edge-star reference algorithm limited to one million input cells")
    marked=np.asarray(marked)
    if marked.ndim!=1 or marked.dtype.kind not in "iu" or not len(marked):
        raise ValueError("marked cells must be a nonempty integer array")
    if marked.min()<0 or marked.max()>=len(cells) or len(np.unique(marked))!=len(marked):
        raise ValueError("invalid or duplicate marked cell IDs")
    exterior,interface=edge_sets(a)
    proposed={}
    for rank,ci in enumerate(marked.tolist()):
        t=cells[ci]
        for edge in sorted((tuple(sorted(e)) for e in t[EDGES]),key=lambda e:(-float(np.linalg.norm(points[e[0]]-points[e[1]])),e)):
            if eligible(edge,exterior,interface,p["edge_policy"]):
                proposed.setdefault(edge,rank)
                if rank_edges is None:
                    break
    incidence={e:[] for e in proposed}
    for i,t in enumerate(cells.tolist()):
        for edge in combinations(sorted(t),2):
            if edge in incidence:
                incidence[edge].append(i)
    if p["parts"] == 1:
        owner = np.zeros(len(cells), dtype=np.int32)
    else:
        from .partition import partition_cells
        owner = partition_cells(points, cells, p["parts"])
    existing_points=set(map(tuple,points))

    def make_task(edge, ids):
        middle=(points[edge[0]]+points[edge[1]])*.5
        if tuple(middle) in existing_points:
            return None
        local_ids,inv=np.unique(cells[ids].ravel(),return_inverse=True)
        local_edge=tuple(int(np.searchsorted(local_ids,i)) for i in edge)
        return (edge,ids,points[local_ids],inv.reshape(-1,4),local_edge,
                middle,a.volumes[ids],p["min_quality"])

    used=set()
    tasks=[]
    good=[]
    reserved=0
    order = (sorted(proposed,key=lambda e:(proposed[e],e)) if rank_edges is None
             else rank_edges(incidence))
    for edge in order:
        ids=incidence[edge]
        labels=set(regions[ids])
        if used.intersection(ids) or (edge in interface and labels!={10,20}) or (edge not in interface and len(labels)!=1):
            continue
        task=make_task(edge,ids)
        if check_before_reserving:
            # A rejected star must not exclude lower-ranked neighbors.
            if task is None:
                continue
            accepted=evaluator([task]) if evaluator is not None else [evaluate_star(task)]
            if not accepted or accepted[0] is None:
                continue
            good.append(accepted[0])
        elif task is not None:
            tasks.append(task)
        used.update(ids)
        reserved+=1
        if reserved>=p["max_edges"]:break

    if not check_before_reserving:
        if evaluator is not None:
            good=evaluator(tasks)
        elif p["workers"]==1:
            good=list(map(evaluate_star,tasks))
        else:
            with ThreadPoolExecutor(max_workers=p["workers"]) as pool:
                good=list(pool.map(evaluate_star,tasks))
        good=[x for x in good if x is not None]
    new_points=[points];replacements={};history=[]
    for edge,ids,midpoint in good:
        mid=len(points)+len(history)
        new_points.append(midpoint.reshape(1,3))
        for ci in ids:
            replacements[ci]=_children(cells[ci:ci+1],edge,mid)
        history.append({"edge":[int(v) for v in edge],"midpoint":int(mid),"cells":[int(v) for v in ids],
                        "owner_partitions":sorted(set(int(x) for x in owner[ids]))})
    t=[];r=[]
    for ci,cell in enumerate(cells):
        if ci in replacements:
            t.extend(replacements[ci]);r.extend([regions[ci]]*2)
        else:t.append(cell);r.append(regions[ci])
    q=np.vstack(new_points);t=np.asarray(t,dtype=np.int64);r=np.asarray(r,dtype=regions.dtype)
    analyze(q,t,r)
    return q,t,r,history
