"""Piecewise least-squares conformal maps of labelled, triangulated surfaces.

All indices are zero-based. Cutting duplicates vertices, never faces. The
indices in chart.nodes[chart.triangles] give the oriented source triangles.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class Chart:
    region: int
    faces: np.ndarray
    nodes: np.ndarray
    triangles: np.ndarray
    uv: np.ndarray
    distortion: np.ndarray
    area_scale: np.ndarray


def _edges(f):
    """Group directed face edges by their unordered pair of endpoint IDs."""
    directed = np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2)
    keys, inv, count = np.unique(
        np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if count.max() > 2:
        raise ValueError("non-manifold edge on wall")
    order = np.argsort(inv.ravel(), kind="stable")
    last = np.cumsum(count) - 1
    paired = last[count == 2]
    return keys, count, order[paired - 1], order[paired]


def _graph(n, a, b, weights=None):
    if weights is None:
        weights = np.ones(len(a))
    graph = coo_matrix((weights, (a, b)), shape=(n, n)).tocsr()
    return graph + graph.T


def _fans(f, a, b):
    """Join corners across uncut edges, keeping the two seam lips separate."""
    def nxt(i):
        return 3 * (i // 3) + (i + 1) % 3

    links = _graph(f.size, np.r_[a, nxt(a)], np.r_[nxt(b), b])
    _, local = connected_components(links)
    nodes = np.empty(local.max() + 1, dtype=int)
    nodes[local] = f.ravel()
    return nodes, local.reshape(-1, 3)


def _orient(f):
    _, _, a, b = _edges(f)
    same = f.ravel()[a] == f.ravel()[b]
    adj = [[] for _ in f]
    for i, j, flip in zip(a // 3, b // 3, same):
        adj[i].append((j, flip))
        adj[j].append((i, flip))
    signs = np.zeros(len(f), dtype=np.int8)
    for seed in range(len(f)):
        if signs[seed]:
            continue
        signs[seed] = 1
        stack = [seed]
        while stack:
            i = stack.pop()
            for j, flip in adj[i]:
                sign = -signs[i] if flip else signs[i]
                if not signs[j]:
                    signs[j] = sign
                    stack.append(j)
                elif signs[j] != sign:
                    raise ValueError("non-orientable wall")
    out = f.copy()
    out[signs < 0] = out[signs < 0, ::-1]
    _, _, a, b = _edges(out)
    if len(_fans(out, a, b)[0]) != len(np.unique(out)):
        raise ValueError("non-manifold vertex on wall")
    return out


def _loops(boundary):
    if not len(boundary):
        return []
    nodes, inv, valence = np.unique(boundary, return_inverse=True, return_counts=True)
    if np.any(valence != 2):
        raise ValueError("wall boundary is not a union of simple cycles")
    n, labels = connected_components(_graph(len(nodes), *inv.reshape(-1, 2).T))
    return [nodes[labels == i] for i in range(n)]


def _metric_graph(x, edges):
    a, b = edges.T
    return _graph(len(x), a, b, np.linalg.norm(x[a] - x[b], axis=1))


def _seams(x, edges, loops):
    """Grow a tree of shortest edge paths between the boundary components."""
    graph = _metric_graph(x, edges)
    tree = set(loops[0])
    remaining = list(loops[1:])
    cuts = set()
    while remaining:
        dist, prev, _ = dijkstra(
            graph, indices=sorted(tree), min_only=True, return_predecessors=True
        )
        _, i, v = min((dist[v], i, v) for i, loop in enumerate(remaining) for v in loop)
        while v not in tree:
            u = prev[v]
            cuts.add((min(u, v), max(u, v)))
            tree.add(v)
            v = u
        tree.update(remaining.pop(i))
    return cuts


def _diameter_pair(graph, candidates):
    """Two geodesic sweeps to choose well-separated seeds."""
    def farthest(i):
        return candidates[np.argmax(dijkstra(graph, indices=i)[candidates])]

    first = farthest(candidates[0])
    return first, farthest(first)


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _simple_boundary(uv, edges):
    """Sweep bounding boxes, rejecting non-neighbour crossings and contacts."""
    segments = uv[edges]
    lo, hi = segments.min(axis=1), segments.max(axis=1)
    eps = 1e-12 * np.ptp(uv, axis=0).max()
    active = []
    for i in np.argsort(lo[:, 0]):
        a, b = segments[i]
        active = [j for j in active if hi[j, 0] >= lo[i, 0] - eps]
        for j in active:
            if hi[j, 1] < lo[i, 1] - eps or hi[i, 1] < lo[j, 1] - eps:
                continue
            if edges[i, 0] in edges[j] or edges[i, 1] in edges[j]:
                continue
            c, d = segments[j]
            if (_cross(b - a, c - a) * _cross(b - a, d - a) <= 0
                    and _cross(d - c, a - c) * _cross(d - c, b - c) <= 0):
                return False
        active.append(i)
    return True


def _lscm(x, f, pins):
    """Minimize the area-weighted Cauchy-Riemann residual on each face."""
    p, q, r = x[f].transpose(1, 0, 2)
    length = np.linalg.norm(q - p, axis=1)
    along = np.einsum("ij,ij->i", q - p, r - p) / length
    twice_area = np.linalg.norm(np.cross(q - p, r - p), axis=1)
    height = twice_area / length
    weight = np.sqrt(0.5 * twice_area)[:, None]
    one = np.ones(len(f))
    gx = np.column_stack((-one, one, 0 * one)) / length[:, None] * weight
    gy = np.column_stack((along / length - 1, -along / length, one)) / height[:, None] * weight
    rows = np.repeat(np.arange(len(f)), 3)
    dx, dy = (coo_matrix((g.ravel(), (rows, f.ravel())), shape=(len(f), len(x))).tocsr()
              for g in (gx, gy))
    # Complex coordinates z = u + i*v. (Dx + i*Dy)z = 0 for a similarity.
    op = dx + 1j * dy
    free = np.setdiff1d(np.arange(len(x)), pins)
    z = np.zeros(len(x), dtype=complex)
    z[pins[1]] = 1.0
    mat = op[:, free]
    adjoint = mat.conjugate().T
    z[free] = spsolve(adjoint @ mat, -(adjoint @ (op @ z)))
    uv = np.column_stack((z.real, z.imag))
    if not np.isfinite(uv).all():
        return None
    a, b, c = uv[f].transpose(1, 0, 2)
    signed = _cross(b - a, c - a)
    if np.any(signed <= 1e-15 * signed.max()):
        return None
    scale = twice_area.sum() / signed.sum()
    jx = (b - a) / length[:, None]
    jy = (c - a - along[:, None] * jx) / height[:, None]
    singular = np.linalg.svd(np.stack((jx, jy), axis=2), compute_uv=False)
    k = singular[:, 0] / singular[:, 1]
    return (uv - uv.mean(axis=0)) * np.sqrt(scale), k, signed * scale / twice_area


def _flatten(points, faces, ids, region, max_k):
    """Try one disk. Closed surfaces, handles or failed maps need a split."""
    nodes, inv = np.unique(faces[ids], return_inverse=True)
    f = inv.reshape(-1, 3)
    edges, count, a, b = _edges(f)
    # Restricting a manifold to one region may separate fans at one node.
    order, f = _fans(f, a, b)
    nodes = nodes[order]
    edges, count, a, b = _edges(f)
    boundary = edges[count == 1]
    loops = _loops(boundary)
    if not loops or len(nodes) - len(edges) + len(f) != 2 - len(loops):
        return None
    if len(loops) > 1:
        cuts = _seams(points[nodes], edges, loops)
        keep = np.array([tuple(e) not in cuts for e in edges[count == 2]])
        order, f = _fans(f, a[keep], b[keep])
        nodes = nodes[order]
        edges, count, _, _ = _edges(f)
        boundary = edges[count == 1]
        loops = _loops(boundary)
    if len(loops) != 1 or len(nodes) - len(edges) + len(f) != 1:
        return None
    x = points[nodes]
    pins = _diameter_pair(_metric_graph(x, edges), loops[0])
    result = _lscm(x, f, pins)
    if result is None:
        return None
    uv, k, scale = result
    if not np.all(k <= max_k) or not _simple_boundary(uv, boundary):
        return None
    return Chart(int(region), ids, nodes, f, uv, k, scale)


def flatten_surface(points, triangles, regions=None, *, max_k=2.5):
    """Map each region to non-overlapping disks. Return one Chart per disk.

    max_k bounds the ratio of the principal stretches in each triangle.
    UV scale is normalized to preserve total area per chart, not per face.
    """
    x = np.asarray(points, dtype=float)
    f = np.asarray(triangles)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite 3D coordinates")
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(x)):
        raise ValueError("expected valid triangle indices")
    if not np.isfinite(max_k) or max_k <= 1:
        raise ValueError("max_k must be finite and greater than 1")
    labels = np.zeros(len(f), dtype=int) if regions is None else np.asarray(regions)
    if labels.shape != (len(f),) or labels.dtype.kind not in "iu":
        raise ValueError("expected one integer region per triangle")
    if len(np.unique(np.sort(f, axis=1), axis=0)) != len(f):
        raise ValueError("duplicate triangle")
    p, q, r = x[f].transpose(1, 0, 2)
    twice_area = np.linalg.norm(np.cross(q - p, r - p), axis=1)
    scale = np.maximum(np.linalg.norm(q - p, axis=1), np.linalg.norm(r - p, axis=1))
    if not np.all(twice_area > 1e-12 * scale**2):
        raise ValueError("degenerate triangle")
    f = _orient(f)
    centers = x[f].mean(axis=1)
    _, _, a, b = _edges(f)
    i, j = a // 3, b // 3
    same = labels[i] == labels[j]
    dual = _metric_graph(centers, np.column_stack((i[same], j[same])))
    n, components = connected_components(dual)
    pending = [np.flatnonzero(components == c) for c in range(n)]
    charts = []
    while pending:
        ids = pending.pop()
        chart = _flatten(x, f, ids, labels[ids[0]], max_k)
        if chart is not None:
            charts.append(chart)
            continue
        if len(ids) == 1:
            raise ValueError(f"cannot parameterize face {ids[0]} at requested distortion")
        graph = dual[ids][:, ids]
        seeds = _diameter_pair(graph, np.arange(len(ids)))
        da, db = dijkstra(graph, indices=list(seeds))
        first = da <= db
        if first.all() or not first.any():
            raise ValueError("cannot split coincident face centers")
        pending.extend([ids[first], ids[~first]])
    return sorted(charts, key=lambda c: (c.region, c.faces[0]))
