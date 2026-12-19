"""Intrinsic face-centre neighbourhoods on a conforming CAD interface."""

import numpy as np

from .config import keys, number, vector


def validate(spec):
    keys(spec, ("center", "radius"), ("max_snap",))
    center = vector(spec["center"], "geodesic.center")
    radius = number(spec["radius"], "geodesic.radius")
    snap = number(spec.get("max_snap", radius), "geodesic.max_snap")
    return center, radius, snap


def select(points, wall, allowed, spec):
    """Snap to a deterministic centroid, then walk only on the allowed CAD sheet."""
    import igl
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    center, radius, snap = validate(spec)
    faces = np.flatnonzero(allowed)
    if not len(faces):
        raise ValueError("empty geodesic search surface")
    keys3 = np.sort(wall[faces], axis=1)
    order = np.lexsort(keys3.T)
    faces = faces[order]
    centers = points[keys3[order]].mean(axis=1)
    distance = np.linalg.norm(centers - center, axis=1)
    tol = 128 * np.finfo(float).eps * max(np.abs(centers).max(), radius)
    nearest = np.flatnonzero(distance <= distance.min() + tol)[0]
    if distance[nearest] > snap + tol:
        raise ValueError("geodesic seed is farther than max_snap from any eligible face centre")

    # A physical port or an excluded CAD face is a barrier. Do not join
    # separate surfaces merely because they touch at a vertex.
    triangles = wall[faces]
    edges = np.sort(
        np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    perm = np.lexsort(edges.T)
    owners = np.tile(np.arange(len(faces)), 3)[perm]
    sorted_edges = edges[perm]
    pair = np.flatnonzero(np.all(sorted_edges[1:] == sorted_edges[:-1], axis=1))
    if np.any(np.diff(pair) == 1):
        raise ValueError("nonmanifold geodesic surface")
    graph = coo_matrix(
        (np.ones(len(pair)), (owners[pair], owners[pair + 1])), shape=(len(faces),) * 2
    )
    _, labels = connected_components(graph, directed=False)
    component = np.flatnonzero(labels == labels[nearest])
    keep = faces[component]
    candidate = np.flatnonzero(
        np.linalg.norm(centers[component] - centers[nearest], axis=1) <= radius + tol
    )
    # Restrict targets, never the geodesic paths, to the Euclidean ball.
    selected = np.zeros(len(wall), bool)
    if len(candidate) == 1:
        selected[keep[candidate]] = True
        return selected
    nodes, local = np.unique(wall[keep], return_inverse=True)
    f = local.reshape(-1, 3).astype(np.int64)
    if not np.all(igl.is_vertex_manifold(f)):
        raise ValueError("geodesic surface has a pinched vertex")
    source = np.array([np.searchsorted(component, nearest)], dtype=np.int64)
    d = igl.exact_geodesic(
        np.ascontiguousarray(points[nodes], dtype=float),
        f,
        FS=source,
        FT=candidate.astype(np.int64),
    )
    if d.shape != candidate.shape or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("invalid interface geodesic distance")
    selected[keep[candidate[d <= radius + tol]]] = True
    return selected
