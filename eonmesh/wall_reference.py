"""Transfer a continuous reference-surface normal field to mesher vertices."""
import numpy as np

from .schema import WALL


def interpolate(points, triangles, values, samples, tolerance):
    """Piecewise-linear nodal interpolation on the original triangulated PLC.

    A shared reference edge has the same value from either incident triangle.
    Reject off-surface samples instead of projecting their geometry.
    """
    try:
        from igl import point_mesh_squared_distance
    except ImportError as exc:
        raise ValueError("reference wall normals require libigl") from exc
    d2, ids, closest = point_mesh_squared_distance(
        np.ascontiguousarray(samples, dtype=float),
        np.ascontiguousarray(points, dtype=float),
        np.ascontiguousarray(triangles, dtype=np.int64))
    ids = np.asarray(ids).ravel()
    d2 = np.asarray(d2).ravel()
    if (len(ids) != len(samples) or np.any(ids < 0) or np.any(ids >= len(triangles))
            or not np.isfinite(d2).all() or np.any(d2 > tolerance**2)):
        raise ValueError("mesher wall nodes do not lie on the reference PLC")
    tri = triangles[ids]
    a,b,c = points[tri].transpose(1,0,2)
    u,v,w = b-a,c-a,closest-a
    uu = np.einsum("ij,ij->i",u,u)
    uv = np.einsum("ij,ij->i",u,v)
    vv = np.einsum("ij,ij->i",v,v)
    wu = np.einsum("ij,ij->i",w,u)
    wv = np.einsum("ij,ij->i",w,v)
    denom = uu*vv-uv*uv
    if np.any(denom <= 0):
        raise ValueError("degenerate reference wall triangle")
    beta = (vv*wu-uv*wv)/denom
    gamma = (uu*wv-uv*wu)/denom
    bary = np.column_stack((1-beta-gamma,beta,gamma))
    if not np.isfinite(bary).all() or np.any(bary < -1e-8) or np.any(bary > 1+1e-8):
        raise ValueError("invalid reference wall barycentric coordinates")
    bary = np.clip(bary,0,1)
    bary /= bary.sum(axis=1)[:,None]
    return np.einsum("ij,ijk->ik",bary,values[tri])


def reference_directions(reference, points, nodes, planes, iterations, weighting):
    from .surface import _directions, normals

    p,f,t = reference
    wall = f[t==WALL]
    base = np.unique(wall)
    ref_planes = []
    for tag in np.unique(t[t!=WALL]):
        cap = f[t==tag]
        rim = np.intersect1d(cap,base)
        n = normals(p,cap).sum(axis=0)
        length = np.linalg.norm(n)
        if not len(rim) or not np.isfinite(length) or length<=0:
            raise ValueError("invalid reference port rim")
        if any(np.intersect1d(rim,other).size for other,_ in ref_planes):
            raise ValueError("reference ports share rim nodes")
        ref_planes.append((rim,n/length))
    values = np.zeros_like(p,dtype=float)
    values[base] = _directions(p,wall,base,ref_planes,iterations,weighting)
    extent = float(np.linalg.norm(np.ptp(p,axis=0)))
    tol = max(extent*1e-8,float(np.max(abs(p)))*64*np.finfo(float).eps)
    result = interpolate(p,wall,values,points[nodes],tol)
    # Project actual rim nodes onto their physical port planes as in the
    # original algorithm. Coordinates and requested offset lengths are fixed.
    for rim,normal in planes:
        local = np.searchsorted(nodes,rim)
        result[local] -= (result[local]@normal)[:,None]*normal
    norm = np.linalg.norm(result,axis=1)
    if not np.isfinite(norm).all() or np.any(norm<=1e-12):
        raise ValueError("reference normal field vanishes at a wall vertex")
    return result/norm[:,None]
