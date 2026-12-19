"""Separate a watertight hollow vessel into two walls and planar annular ports."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .config import SCALES
from .surface_prep import _orient, _read


@dataclass
class Port:
    center: np.ndarray
    normal: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    area: float

    def info(self, index):
        return dict(
            id=index,
            center_mm=self.center.tolist(),
            normal=self.normal.tolist(),
            lumen_area_mm2=float(self.area),
        )


def edges(f):
    oriented = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
    e, ids, c = np.unique(
        np.sort(oriented, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return e, ids.reshape(f.shape), c


def _components(n, i, j):
    graph = coo_matrix((np.ones(len(i), dtype=np.uint8), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _annulus(points, tri, normal):
    e, inv, c = edges(tri)
    rim = e[c == 1]
    ids, index, degree = np.unique(rim, return_inverse=True, return_counts=True)
    if len(ids) < 6 or not (degree == 2).all():
        return None
    u, v = index.reshape(-1, 2).T
    groups = _components(len(ids), u, v)
    if groups.max() != 1:
        return None
    xyz = points[np.unique(tri)]
    center = xyz.mean(0)
    basis = np.linalg.svd(xyz - center, full_matrices=False)[2]
    w = basis[-1]
    if np.dot(w, normal) < 0:
        w = -w
    if np.max(abs((xyz - center) @ w)) > 4e-5 * np.linalg.norm(np.ptp(xyz, axis=0)):
        return None
    # A consistently oriented annulus has two oppositely wound boundary loops.
    directed = np.stack([tri, np.roll(tri, -1, axis=1)], axis=-1).reshape(-1, 2)
    directed = directed[c[inv.ravel()] == 1]
    loops = []
    for part in (0, 1):
        ring = directed[np.isin(directed[:, 0], ids[groups == part])]
        a, b = points[ring].transpose(1, 0, 2) - center
        area = np.cross(a, b).sum(0) @ w * 0.5
        loops.append((area, ring))
    loops.sort(key=lambda elem: elem[0])
    (neg, small), (pos, large) = loops
    if not 0 < -neg < pos:
        return None
    return Port(center, w, small, large, -neg)


def split_wall(points, tri):
    """Find connected planar annuli, then identify the walls by their boundary loops."""
    from igl.copyleft import cgal

    if _orient(tri, len(points)):
        raise ValueError("expected a closed wall with annular end faces")
    a, b, c = points[tri].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    vol = float(np.sum((a - points.mean(0)) * normal) / 6)
    if vol == 0:
        raise ValueError("zero wall volume")
    if vol < 0:
        tri = tri[:, ::-1].copy()
        normal = -normal
    if len(cgal.remesh_self_intersections(points, tri, detect_only=True, first_only=True)[2]):
        raise ValueError("self-intersecting input wall")
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    i = tri.ravel()
    j = np.roll(tri, -1, axis=1).ravel()
    x, y = (np.argsort(np.minimum(i, j) * len(points) + np.maximum(i, j)) // 3).reshape(-1, 2).T
    parallel = np.sum(normal[x] * normal[y], axis=1) > np.cos(np.deg2rad(0.5))
    parts = _components(len(tri), x[parallel], y[parallel])
    counts = np.bincount(parts)
    order = np.argsort(parts)
    ends = np.cumsum(counts)
    ports = []
    caps = np.zeros(len(tri), bool)
    for k in np.flatnonzero(counts >= 6):
        idx = order[ends[k] - counts[k] : ends[k]]
        port = _annulus(points, tri[idx], normal[idx].mean(0))
        if port is not None:
            caps[idx] = True
            ports.append(port)
    if len(ports) < 2:
        raise ValueError("need at least two planar annular ports on a closed hollow tube")
    keep = ~(caps[x] | caps[y])
    label = _components(len(tri), x[keep], y[keep])
    sides = np.unique(label[~caps])
    if len(sides) != 2:
        raise ValueError("ports must separate exactly one lumen and one outer wall")
    loops = [
        np.unique(np.concatenate([getattr(p, name) for p in ports])) for name in ("inner", "outer")
    ]
    walls = {}
    for group in sides:
        f = tri[label == group]
        e, _, c = edges(f)
        boundary = np.unique(e[c == 1])
        for tag, expected in zip((3, 14), loops):
            if np.array_equal(boundary, expected):
                walls[tag] = f
    if set(walls) != {3, 14}:
        raise ValueError("inconsistent inner and outer rim assignment")
    ports.sort(key=lambda p: tuple(p.center))
    return walls, ports, abs(vol)


def load_wall(path, units):
    if Path(path).suffix.lower() != ".stl" or units not in SCALES:
        raise ValueError("expected a wall STL and known units")
    points, tri, _ = _read(path, None)
    points *= SCALES[units] * 1000.0
    walls, ports, volume = split_wall(points, tri)
    info = dict(
        points=len(points),
        triangles=len(tri),
        wall_volume_mm3=volume,
        ports=[p.info(i + 1) for i, p in enumerate(ports)],
    )
    return points, walls, ports, info


def port_order(ports, order=None):
    """First entry is the inlet. Remaining entries receive 2, 100, 101, ..."""
    if order is None:
        first = max(range(len(ports)), key=lambda i: ports[i].area)
        return [first + 1] + [i + 1 for i in range(len(ports)) if i != first]
    if any(type(i) is not int for i in order) or sorted(order) != list(range(1, len(ports) + 1)):
        raise ValueError("port order must contain every port ID exactly once")
    return list(order)
