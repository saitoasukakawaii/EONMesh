"""Conforming piecewise-linear surface sizing by discrete normal variation."""
from collections import defaultdict
import numpy as np

from .config import keys, number


def settings(cfg):
    keys(cfg,("min_size","max_size"),("angle_deg","gradation","max_faces"))
    lo=number(cfg["min_size"],"surface min_size")
    hi=number(cfg["max_size"],"surface max_size")
    angle=number(cfg.get("angle_deg",20),"surface angle_deg")
    grad=number(cfg.get("gradation",.5),"surface gradation")
    cap=cfg.get("max_faces",500000)
    if lo>hi or not 0<angle<=90 or not 0<grad<=1 or type(cap) is not int or not 4<=cap<=5000000:
        raise ValueError("invalid surface sizing controls")
    return lo,hi,np.deg2rad(angle),grad,cap


def targets(points,faces,tags,cfg):
    """Discrete curvature proxy theta / dual centroid distance; lock tag seams.

    The proxy is not a reach/medial-axis estimate and cannot detect nearby
    nonadjacent walls. It is a resolution control on the supplied PLC.
    """
    lo,hi,angle,grad,_=settings(cfg)
    a,b,c=points[faces].transpose(1,0,2)
    normals=np.cross(b-a,c-a)
    length=np.linalg.norm(normals,axis=1)
    if not np.isfinite(length).all() or np.any(length<=0):
        raise ValueError("degenerate surface sizing face")
    normals/=length[:,None]
    cent=(a+b+c)/3
    incidence=defaultdict(list)
    for i,(a,b,c) in enumerate(faces.tolist()):
        for u,v in ((a,b),(b,c),(c,a)):
            incidence[min(u,v),max(u,v)].append(i)
    h=np.full(len(points),hi)
    edges=[]
    for (u,v),ids in incidence.items():
        if len(ids)!=2:
            raise ValueError("surface sizing requires a closed manifold PLC")
        i,j=ids
        length=float(np.linalg.norm(points[u]-points[v]))
        edges.append((u,v,length))
        theta=np.arctan2(np.linalg.norm(np.cross(normals[i],normals[j])),
                         np.clip(normals[i]@normals[j],-1,1))
        if tags[i]!=tags[j]:
            value=lo
        elif theta>1e-10:
            value=np.clip(angle*np.linalg.norm(cent[i]-cent[j])/theta,lo,hi)
        else:
            value=hi
        h[u]=min(h[u],value);h[v]=min(h[v],value)
    # Multi-source Dijkstra: enforce the Lipschitz edge sizing bound
    # h(v)<=h(u)+gradation*length(u,v) on the original surface graph.
    import heapq
    adj=defaultdict(list)
    for u,v,length in edges:
        adj[u].append((v,length));adj[v].append((u,length))
    heap=[(float(x),i) for i,x in enumerate(h)]
    heapq.heapify(heap)
    while heap:
        size,u=heapq.heappop(heap)
        if size!=h[u]:continue
        for v,length in adj[u]:
            candidate=size+grad*length
            if candidate<h[v]:
                h[v]=candidate;heapq.heappush(heap,(candidate,v))
    return h


def refine(points,faces,tags,cfg):
    """Split marked edges consistently on both incident triangles, no projection."""
    lo,hi,angle,grad,cap=settings(cfg)
    h=targets(points,faces,tags,cfg)
    xyz=list(np.asarray(points,float));size=list(h)
    faces=np.asarray(faces,dtype=np.int64);tags=np.asarray(tags)
    for _ in range(32):
        mids={};children=[];labels=[]
        for tri,tag in zip(faces.tolist(),tags):
            a,b,c=tri
            local=[tuple(tri)]
            edges=[(a,b),(b,c),(c,a)]
            # A common deterministic longest-first edge order on this face.
            edges.sort(key=lambda e:(-np.linalg.norm(xyz[e[0]]-xyz[e[1]]),tuple(sorted(e))))
            for u,v in edges:
                if np.linalg.norm(xyz[u]-xyz[v])<=min(size[u],size[v])*(1+1e-12):
                    continue
                edge=tuple(sorted((u,v)))
                if edge not in mids:
                    mids[edge]=len(xyz)
                    xyz.append((xyz[u]+xyz[v])*.5)
                    size.append((size[u]+size[v])*.5)
                mid=mids[edge]
                for i,face in enumerate(local):
                    if u in face and v in face:
                        # Preserve the current cyclic orientation, not the
                        # orientation of the original edge after another split.
                        k=next(k for k in range(3) if {face[k],face[(k+1)%3]}=={u,v})
                        x,y,z=face[k],face[(k+1)%3],face[(k+2)%3]
                        local[i]=(x,mid,z);local.append((mid,y,z))
                        break
            children.extend(local);labels.extend([tag]*len(local))
            if len(children)>cap:
                raise ValueError("surface sizing face budget exceeded")
        if not mids:
            return np.asarray(xyz),faces,tags,np.asarray(size)
        faces=np.asarray(children,dtype=np.int64);tags=np.asarray(labels)
    raise ValueError("surface sizing refinement did not converge")
