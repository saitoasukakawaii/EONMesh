"""Bounded reference audit for a single face-connected mixed mesh."""
from itertools import combinations

import numpy as np

from .pyramid_quality import pyramid5_metrics
from .quality import _metrics, _OUTWARD
from .wedge_quality import _QUAD, _TRI, _wedge_metrics


_PYRAMID = ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))


def _cells(values, width, n):
    if values is None:
        return np.empty((0, width), dtype=np.intp)
    a = np.asarray(values)
    if (a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in "iu"
            or np.any(a < 0) or np.any(a >= n)
            or np.any(np.diff(np.sort(a, axis=1), axis=1) == 0)):
        raise ValueError(f"invalid {width}-node cell connectivity")
    return a.astype(np.intp, copy=False)


def _cycle(face):
    i = face.index(min(face))
    return face[i:] + face[:i]


def _incidence(blocks):
    faces = {}
    graph = []
    for cells, local_faces in blocks:
        for cell in cells.tolist():
            owner = len(graph)
            graph.append([])
            for local in local_faces:
                face = tuple(cell[i] for i in local)
                key = tuple(sorted(face))
                if key not in faces:
                    faces[key] = (face, owner, -1)
                    continue
                first, other, neighbor = faces[key]
                if neighbor != -1:
                    raise ValueError("nonmanifold mixed face")
                if _cycle(first) != _cycle(face[::-1]):
                    raise ValueError("inconsistent shared face orientation or cycle")
                graph[owner].append(other)
                graph[other].append(owner)
                faces[key] = (first, other, owner)

    # A split quad is invisible to separate triangle and quad pairing.
    for key in faces:
        if len(key) == 4 and any(t in faces for t in combinations(key, 3)):
            raise ValueError("triangle overlaps a quadrilateral by node identity")

    edges = {}
    for face, _, neighbor in faces.values():
        if neighbor != -1:
            continue
        for a, b in zip(face, face[1:] + face[:1]):
            key = (min(a, b), max(a, b))
            if key in edges:
                if edges[key] != (b, a):
                    raise ValueError("nonmanifold or misoriented exterior edge")
                edges[key] = None
            else:
                edges[key] = (a, b)
    if not edges or any(value is not None for value in edges.values()):
        raise ValueError("missing or open mixed exterior")
    seen = {0}
    stack = [0]
    while stack:
        for other in graph[stack.pop()]:
            if other not in seen:
                seen.add(other)
                stack.append(other)
    if len(seen) != len(graph):
        raise ValueError("mixed mesh is not face-connected")
    return tuple(faces.values())


def audit_transition(points, *, tets=None, wedges=None, pyramids=None, backend="python"):
    """Return cell volumes, quality minima and outward (face, owner, neighbor).

    Zero-based cell IDs concatenate Tet4, Wedge6, Pyramid5 in input order.
    Exterior neighbors are -1. This checks incidence by node ID, not
    geometric overlap or the intended shape of the exterior.
    """
    p = np.asarray(points)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all()):
        raise ValueError("invalid mixed coordinates")
    p = p.astype(float, copy=False)
    t = _cells(tets, 4, len(p))
    w = _cells(wedges, 6, len(p))
    y = _cells(pyramids, 5, len(p))
    if backend == "native":
        from .native import core
        return core().mixed(p, t, w, y)
    if backend != "python":
        raise ValueError("unknown mixed mesh backend")
    if not 1 <= len(t) + len(w) + len(y) <= 50000:
        raise ValueError("expected 1 to 50000 mixed cells")
    minima = {}
    volumes = []
    if len(t):
        v, ratio = _metrics(p, t)
        minima["tet4_mean_ratio"] = float(ratio.min())
        volumes.append(v)
    if len(w):
        det, v = _wedge_metrics(p, w)
        minima["wedge6_jacobian"] = float(det.min())
        volumes.append(v)
    if len(y):
        metrics = pyramid5_metrics(p, y)
        minima["pyramid5_reduced_scaled_jacobian"] = float(
            metrics["min_reduced_scaled_jacobian"].min())
        volumes.append(metrics["volume"])
    faces = _incidence(((t, _OUTWARD), (w, (*_TRI, *_QUAD)), (y, _PYRAMID)))
    return dict(volumes=np.concatenate(volumes), minima=minima, faces=faces)
