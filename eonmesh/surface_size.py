"""Conforming surface refinement from normal variation and local caliber."""

import heapq
from collections import defaultdict

import numpy as np

from . import surface_centerline
from .schema import WALL, keys, number


def settings(cfg):
    keys(cfg, ("min_size", "max_size"), ("angle_deg", "gradation", "max_faces", "centerline"))
    lo = number(cfg["min_size"], "surface min_size")
    hi = number(cfg["max_size"], "surface max_size")
    angle = number(cfg.get("angle_deg", 20), "surface angle_deg")
    grad = number(cfg.get("gradation", 0.5), "surface gradation")
    cap = cfg.get("max_faces", 500000)
    if (
        lo > hi
        or not 0 < angle <= 90
        or not 0 < grad <= 1
        or type(cap) is not int
        or not 4 <= cap <= 5000000
    ):
        raise ValueError("invalid surface sizing controls")
    if "centerline" in cfg:
        surface_centerline.settings(cfg["centerline"])
    return lo, hi, np.deg2rad(angle), grad, cap


def targets(points, faces, tags, cfg):
    """Return graded size limits at the input vertices in recipe units."""
    return _initial(points, np.asarray(faces), np.asarray(tags), cfg, settings(cfg))[0]


def _initial(points, faces, tags, cfg, controls):
    """Combine the curvature proxy theta / dual centroid distance with caliber.

    The proxy is not a reach/medial-axis estimate and cannot detect nearby
    nonadjacent walls. It is a resolution control on the supplied PLC.
    """
    lo, hi, angle, grad, _ = controls
    points = np.asarray(points, dtype=float)
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    length = np.linalg.norm(normals, axis=1)
    if not np.isfinite(length).all() or np.any(length <= 0):
        raise ValueError("degenerate surface sizing face")
    normals /= length[:, None]
    cent = (a + b + c) / 3
    incidence = defaultdict(list)
    for i, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            incidence[min(u, v), max(u, v)].append(i)
    if any(len(ids) != 2 for ids in incidence.values()):
        raise ValueError("surface sizing requires a closed manifold PLC")
    h = np.full(len(points), hi)
    field = None
    if "centerline" in cfg:
        field = surface_centerline.WallSizing(points, faces, tags, cfg)
        ids = np.unique(faces[tags == WALL])
        h[ids] = field.sample(points[ids])
    edges = []
    for (u, v), ids in incidence.items():
        i, j = ids
        length = float(np.linalg.norm(points[u] - points[v]))
        edges.append((u, v, length))
        theta = np.arctan2(
            np.linalg.norm(np.cross(normals[i], normals[j])),
            np.clip(normals[i] @ normals[j], -1, 1),
        )
        if tags[i] != tags[j]:
            # At a port rim, the angle to the cap is not wall curvature.
            # Retain the old seam policy for recipes without a centerline.
            value = lo if field is None else hi
        elif theta > 1e-10:
            value = np.clip(angle * np.linalg.norm(cent[i] - cent[j]) / theta, lo, hi)
        else:
            value = hi
        h[u] = min(h[u], value)
        h[v] = min(h[v], value)
    _grade(h, edges, grad)
    return h, field


def _grade(h, edges, grad):
    # Multi-source Dijkstra: h(v)<=h(u)+gradation*length(u,v).
    adj = defaultdict(list)
    for u, v, length in edges:
        adj[u].append((v, length))
        adj[v].append((u, length))
    heap = [(float(x), i) for i, x in enumerate(h)]
    heapq.heapify(heap)
    while heap:
        size, u = heapq.heappop(heap)
        if size != h[u]:
            continue
        for v, length in adj[u]:
            candidate = size + grad * length
            if candidate < h[v]:
                h[v] = candidate
                heapq.heappush(heap, (candidate, v))


def _wall_midpoints(xyz, faces, tags, field):
    """Detect narrow sections even when a coarse edge spans a local constriction."""
    wall = faces[tags == WALL]
    edges = np.vstack((wall[:, :2], wall[:, 1:], wall[:, ::2]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = np.asarray(xyz)[edges.T]
    # Edges shorter than the lower bound cannot require a split.
    keep = np.linalg.norm(a - b, axis=1) > field.low
    edges, a, b = edges[keep], a[keep], b[keep]
    return dict(zip(map(tuple, edges.tolist()), field.sample((a + b) * 0.5)))


def refine(points, faces, tags, cfg):
    """Split marked edges consistently on both incident triangles, no projection."""
    controls = settings(cfg)
    _, _, _, grad, cap = controls
    faces = np.asarray(faces, dtype=np.int64)
    tags = np.asarray(tags)
    if len(faces) > cap:
        raise ValueError("surface sizing face budget exceeded")
    h, field = _initial(points, faces, tags, cfg, controls)
    xyz = list(np.asarray(points, float))
    size = list(h)
    for _ in range(32):
        samples = _wall_midpoints(xyz, faces, tags, field) if field is not None else {}
        mids = {}
        children = []
        labels = []
        for tri, tag in zip(faces.tolist(), tags):
            a, b, c = tri
            local = [tuple(tri)]
            edges = [(a, b), (b, c), (c, a)]
            # A common deterministic longest-first edge order on this face.
            edges.sort(key=lambda e: (-np.linalg.norm(xyz[e[0]] - xyz[e[1]]), tuple(sorted(e))))
            for u, v in edges:
                edge = tuple(sorted((u, v)))
                target = samples.get(edge, np.inf)
                if np.linalg.norm(xyz[u] - xyz[v]) <= min(size[u], size[v], target) * (1 + 1e-12):
                    continue
                if edge not in mids:
                    mids[edge] = len(xyz)
                    xyz.append((xyz[u] + xyz[v]) * 0.5)
                    size.append(min((size[u] + size[v]) * 0.5, target))
                mid = mids[edge]
                for i, face in enumerate(local):
                    if u in face and v in face:
                        # Preserve the current cyclic orientation, not the
                        # orientation of the original edge after another split.
                        k = next(k for k in range(3) if {face[k], face[(k + 1) % 3]} == {u, v})
                        x, y, z = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
                        local[i] = (x, mid, z)
                        local.append((mid, y, z))
                        break
            children.extend(local)
            labels.extend([tag] * len(local))
            if len(children) > cap:
                raise ValueError("surface sizing face budget exceeded")
        if not mids:
            return np.asarray(xyz), faces, tags, np.asarray(size)
        faces = np.asarray(children, dtype=np.int64)
        tags = np.asarray(labels)
        if field is not None:
            # Reapply gradation after sampling new points at constrictions.
            # Each oriented manifold edge occurs once in each direction.
            edges = [
                (i, j, np.linalg.norm(xyz[i] - xyz[j]))
                for a, b, c in children
                for i, j in ((a, b), (b, c), (c, a))
                if i < j
            ]
            _grade(size, edges, grad)
    raise ValueError("surface sizing refinement did not converge")
