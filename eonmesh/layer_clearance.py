"""Bounded inward-ray clearance caps for prescribed fluid layer thickness.

This is a preflight heuristic on the unchanged triangulated lumen wall.
It is not a certificate of clearance between all swept columns.
"""
from heapq import heapify, heappop, heappush

import numpy as np

from .schema import keys, number


def settings(cfg):
    keys(cfg, (), ("fraction", "min_fraction"))
    fraction = number(cfg.get("fraction", .45), "clearance_guard.fraction")
    minimum = number(cfg.get("min_fraction", .25), "clearance_guard.min_fraction")
    if fraction > .5 or minimum > 1:
        raise ValueError("clearance_guard fraction must be in (0,0.5] and min_fraction in (0,1]")
    return dict(fraction=fraction, min_fraction=minimum)


def _first_hit(origin, direction, vertices, faces, node):
    """Nearest positive transverse ray/triangle hit in normalized coordinates.

    Ignore triangles incident on the source vertex. Include triangle-edge
    hits within a numerical barycentric tolerance. Coplanar and unresolved
    near-parallel intersections are deliberately not treated as ray hits;
    the actual swept-shell collision gate remains mandatory.
    """
    a, b, c = vertices.transpose(1, 0, 2)
    e1, e2 = b-a, c-a
    cross = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, cross)
    eps = 64*np.finfo(float).eps
    valid = (~np.any(faces == node, axis=1)
             & (np.abs(det) > eps*np.linalg.norm(e1, axis=1)*np.linalg.norm(e2, axis=1)))
    inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
    offset = origin-a
    u = np.einsum("ij,ij->i", offset, cross)*inv
    q = np.cross(offset, e1)
    v = (q@direction)*inv
    distance = np.einsum("ij,ij->i", e2, q)*inv
    tol = 1e-12
    good = (valid & (u >= -tol) & (v >= -tol) & (u+v <= 1+tol)
            & (distance > eps) & np.isfinite(distance))
    return float(distance[good].min()) if good.any() else np.inf


def _propagate(cap, edges, ratio):
    """Largest edge-ratio feasible field not above cap, by multi-source Dijkstra."""
    result = cap.copy()
    adj = [[] for _ in result]
    for a, b in edges.tolist():
        adj[a].append(b)
        adj[b].append(a)
    heap = [(float(v), i) for i, v in enumerate(result)]
    heapify(heap)
    while heap:
        value, i = heappop(heap)
        if value != result[i]:
            continue
        candidate = value*ratio
        for j in adj[i]:
            if candidate < result[j]:
                result[j] = candidate
                heappush(heap, (candidate, j))
    return result


def limit(points, wall, nodes, inward, requested, cfg, *, max_neighbor_ratio):
    """Return only a bounded reduction of requested wall-column lengths.

    All geometry and lengths use the same units. The cap is a fraction of
    the first forward transverse hit on any nonincident wall triangle.
    No-hit rays retain their prescribed lengths. Ratio propagation can
    reduce nearby columns but cannot increase any cap. Refuse a result
    below the explicitly permitted fraction of its original prescription.
    No layer count, wall coordinates, tags, or directions change.
    """
    policy = settings(cfg)
    ratio = number(max_neighbor_ratio, "clearance_guard neighbor ratio")
    if not 1 <= ratio <= 10:
        raise ValueError("clearance_guard neighbor ratio must be in [1,10]")
    p, f, n, d, h = map(np.asarray, (points, wall, nodes, inward, requested))
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or f.ndim != 2 or f.shape[1] != 3
            or f.dtype.kind not in "iu" or not len(f) or f.min() < 0 or f.max() >= len(p)
            or np.any(np.diff(np.sort(f, axis=1), axis=1) == 0)
            or n.ndim != 1 or n.dtype.kind not in "iu"
            or not np.array_equal(n, np.unique(f))
            or d.shape != (len(n), 3) or h.shape != (len(n),)
            or d.dtype.kind not in "iuf" or h.dtype.kind not in "iuf"
            or not np.isfinite(d).all() or not np.isfinite(h).all() or np.any(h <= 0)):
        raise ValueError("invalid clearance_guard wall field")
    if len(n)*len(f) > 20000000:
        raise ValueError("reference clearance_guard ray work budget exceeded")
    d = d.astype(float, copy=False)
    if not np.allclose(np.linalg.norm(d, axis=1), 1., rtol=1e-10, atol=0):
        raise ValueError("clearance_guard requires unit inward directions")
    x = p.astype(float, copy=False)
    origin = x[n[0]]
    x = x-origin
    scale = float(np.max(np.abs(x[n])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid clearance_guard wall scale")
    x /= scale
    vertices = x[f]
    distances = np.array([_first_hit(x[i], v, vertices, f, i) for i, v in zip(n, d)])*scale
    caps = np.minimum(h, distances*policy["fraction"])
    local = np.searchsorted(n, f)
    edges = np.unique(np.sort(local[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    out = _propagate(caps, edges, ratio)
    if not np.isfinite(out).all() or np.any(out <= 0) or np.any(out < h*policy["min_fraction"]*(1-1e-12)):
        raise ValueError("clearance_guard reduction exceeds permitted minimum thickness fraction")
    a, b = out[edges[:, 0]], out[edges[:, 1]]
    worst = float(np.max(np.maximum(a,b)/np.minimum(a,b)))
    if worst > ratio*(1+1e-12) or np.any(out > h):
        raise ValueError("clearance_guard effective field violates cap")
    hit = np.isfinite(distances)
    return out, dict(settings=policy, rays=int(len(n)), transverse_hits=int(hit.sum()),
                     directly_capped_nodes=int(np.count_nonzero(caps < h*(1-1e-10))),
                     reduced_nodes=int(np.count_nonzero(out < h*(1-1e-10))),
                     min_retained_fraction=float(np.min(out/h)),
                     min_effective_recipe_units=float(out.min()),
                     max_effective_recipe_units=float(out.max()),
                     max_effective_neighbor_ratio=worst, neighbor_ratio_limit=ratio,
                     ray_clearance_is_heuristic=True, swept_collision_certified=False)
