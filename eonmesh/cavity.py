"""Conservative local bistellar operations for common-node, positive Tet4 meshes."""
from itertools import combinations
import numpy as np

from .quality import analyze, _tet_face_order, _face_vertices, _metrics
from .config import keys, number


def oriented(points,cells):
    cells=np.asarray(cells,dtype=np.int64).copy()
    a,b,c,d=points[cells].transpose(1,0,2)
    det=np.einsum("ij,ij->i",b-a,np.cross(c-a,d-a))
    cells[det<0]=cells[det<0][:,[1,0,2,3]]
    return cells


def _local(points,cells):
    ids,inv=np.unique(cells.ravel(),return_inverse=True)
    a=analyze(points[ids],inv.reshape(-1,4),np.ones(len(cells),dtype=int))
    # Oriented canonical cyclic permutations (do not erase winding).
    f=ids[a.faces]
    f=np.take_along_axis(f,(f.argmin(axis=1)[:,None]+np.arange(3))%3,axis=1)
    return a,sorted(map(tuple,f.tolist()))


def admissible(points,old,new,floor):
    """Same oriented boundary and volume; strictly better worst quality.

    The two triangulations must be geometrically valid individually. Callers
    also prove the bipyramid diagonal pierces its common face, and prevent
    topology conflicts with the rest of the mesh.
    """
    try:
        a,fa=_local(points,old)
        b,fb=_local(points,new)
    except ValueError:
        return None
    if fa!=fb or not np.isclose(a.volumes.sum(),b.volumes.sum(),rtol=1e-12,atol=0):
        return None
    if b.mean_ratio.min()<floor or b.mean_ratio.min()<=a.mean_ratio.min()+1e-12:
        return None
    if b.mean_ratio.mean()<a.mean_ratio.mean()-1e-12:
        return None
    return float(b.mean_ratio.min()-a.mean_ratio.min())


def _pierces(points,face,d,e):
    a,b,c=points[list(face)]
    u=points[d];v=points[e]
    try:
        x=np.linalg.solve(np.column_stack((b-a,c-a,u-v)),u-a)
    except np.linalg.LinAlgError:
        return False
    i,j,k=x
    tol=1e-10
    return bool(i>tol and j>tol and i+j<1-tol and tol<k<1-tol)


def settings(cfg):
    keys(cfg,(),("passes","max_operations","target","min_quality","enable_44"))
    p=cfg.get("passes",2);n=cfg.get("max_operations",1000)
    target=number(cfg.get("target",.4),"target")
    floor=number(cfg.get("min_quality",.01),"min_quality")
    if type(p) is not int or not 1<=p<=10 or type(n) is not int or not 1<=n<=100000 or not 0<floor<=target<=1:
        raise ValueError("invalid cavity settings")
    enable_44=cfg.get("enable_44",False)
    if type(enable_44) is not bool:raise ValueError("enable_44 must be boolean")
    out={"passes":p,"max_operations":n,"target":target,"min_quality":floor}
    if enable_44:out["enable_44"]=True
    return out


def improve(points,cells,regions,config):
    """2-to-3, inverse 3-to-2, opt-in convex 4-to-4 flips.

    No new vertices. Only same-material cavities; all external and material
    interface triangles remain exactly the same. No general edge collapse.
    """
    cfg=settings(config)
    if len(cells)>500000:
        raise ValueError("reference cavity algorithm limited to 500000 input cells")
    cells=np.asarray(cells,dtype=np.int64).copy()
    regions=np.asarray(regions).copy()
    analyze(points,cells,regions)
    history=[]
    for _ in range(cfg["passes"]):
        a=analyze(points,cells,regions)
        if len(history)>=cfg["max_operations"]:break
        order,pair=_tet_face_order(cells)
        left,right=order[:-1][pair],order[1:][pair]
        existing_faces={tuple(sorted(f)) for f in cells[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)}
        all_edges={}
        for i,t in enumerate(cells.tolist()):
            for edge in combinations(sorted(t),2):
                all_edges.setdefault(edge,[]).append(i)
        trials=[]
        # Bound the expensive geometric cavity tests to candidates containing a
        # cell below target. All topology incidence is still exact.
        for l,r in zip(left,right):
            i,j=int(l//4),int(r//4)
            if regions[i]!=regions[j] or min(a.mean_ratio[i],a.mean_ratio[j])>=cfg["target"]:continue
            face=tuple(sorted(set(cells[i])&set(cells[j])))
            d=int(cells[i,int(l%4)]);e=int(cells[j,int(r%4)])
            if tuple(sorted((d,e))) in all_edges or not _pierces(points,face,d,e):continue
            x,y,z=face
            new=oriented(points,[[d,e,x,y],[d,e,y,z],[d,e,z,x]])
            old=cells[[i,j]]
            gain=admissible(points,old,new,cfg["min_quality"])
            if gain is not None:trials.append((gain,(i,j),new,"2-3"))
        for (d,e),ids in all_edges.items():
            if len(ids)!=3 or len(set(regions[ids]))!=1 or min(a.mean_ratio[ids])>=cfg["target"]:continue
            face=tuple(sorted(set(cells[ids].ravel())-{d,e}))
            if len(face)!=3 or face in existing_faces or not _pierces(points,face,d,e):continue
            expected={frozenset((d,e,x,y)) for x,y in combinations(face,2)}
            if {frozenset(t) for t in cells[ids]}!=expected:continue
            new=oriented(points,[[d,*face],[e,*face]])
            gain=admissible(points,cells[ids],new,cfg["min_quality"])
            if gain is not None:trials.append((gain,tuple(ids),new,"3-2"))
        if cfg.get("enable_44",False):
            from .cavity44 import alternatives

            for edge,ids in all_edges.items():
                if len(ids)!=4 or len(set(regions[ids]))!=1 or min(a.mean_ratio[ids])>=cfg["target"]:continue
                old=cells[ids]
                for diagonal,new in alternatives(points,old):
                    if diagonal in all_edges:continue
                    gain=admissible(points,old,new,cfg["min_quality"])
                    if gain is not None:trials.append((gain,tuple(ids),new,"4-4"))
        used=set();occupied=set();accepted=[]
        for gain,ids,new,kind in sorted(trials,key=lambda v:(-v[0],v[1],v[3])):
            verts=set(cells[list(ids)].ravel())
            if occupied&verts or len(history)+len(accepted)>=cfg["max_operations"]:continue
            used.update(ids);occupied.update(verts)
            accepted.append((ids,new,kind,gain))
        if not accepted:break
        keep=np.ones(len(cells),dtype=bool);keep[list(used)]=False
        next_cells=np.vstack([cells[keep],*(v[1] for v in accepted)])
        next_regions=np.concatenate([regions[keep],*(np.full(len(new),regions[ids[0]],dtype=regions.dtype)
                                            for ids,new,_,_ in accepted)])
        qa=analyze(points,next_cells,next_regions)
        # A local gain cannot justify degrading any global region statistic.
        if any(qa.report["regions"][k]["mean_ratio"][m]+1e-12<row["mean_ratio"][m]
               for k,row in a.report["regions"].items() for m in ("min","p05","mean")):break
        for ids,new,kind,gain in accepted:
            history.append({"kind":kind,"old_cells":cells[list(ids)].tolist(),
                            "new_cells":new.tolist(),"region":int(regions[ids[0]]),"min_gain":gain})
        cells,regions=next_cells,next_regions
    return cells,regions,history
