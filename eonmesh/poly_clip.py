"""Convex polyhedron plane cuts and material-aware assembly of volume fragments."""

from collections import defaultdict

import numpy as np

from .polyhedral import _closed, audit, rotate
from .quality import _OUTWARD


class Cutter:
    """All encounters with an edge and a given plane share one intersection."""

    def __init__(self, points, cells, a, tags):
        self.points = list(points)
        self.cells = cells
        self.labels = {
            tuple(sorted(f)): int(k) for f, k in zip(a.faces.tolist(), tags, strict=True)
        }
        self.cache = {}
        self.length = float(np.ptp(points, axis=0).max())
        self.eps = self.length * 2.0e-13

    def tet(self, k):
        faces = self.cells[k, _OUTWARD].tolist()
        return [(tuple(f), self.labels.get(tuple(sorted(f)), 0)) for f in faces]

    def clip_face(self, f, token, distances, cut):
        a, b = [], []
        for i, right in enumerate(f):
            left = f[i - 1]
            u, v = distances[left], distances[right]
            if u * v < 0:
                key = (token, min(left, right), max(left, right))
                if key not in self.cache:
                    t = u / (u - v)
                    x = self.points[left] + t * (self.points[right] - self.points[left])
                    self.cache[key] = len(self.points)
                    self.points.append(x)
                index = self.cache[key]
                cut.add(index)
                a.append(index)
                b.append(index)
            if v <= 0:
                a.append(right)
            if v >= 0:
                b.append(right)
            if v == 0:
                cut.add(right)
        return tuple(a), tuple(b)

    def split(self, faces, token, point, normal):
        vertices = sorted({i for f, _ in faces for i in f})
        xyz = np.array([self.points[i] for i in vertices])
        vals = (xyz - point) @ normal
        if vals.max() <= self.eps:
            return faces, None
        if vals.min() >= -self.eps:
            return None, faces
        distances = {
            v: (float(d) if abs(d) > self.eps else 0.0) for v, d in zip(vertices, vals, strict=True)
        }
        low, high, cut = [], [], set()
        for f, tag in faces:
            a, b = self.clip_face(f, token, distances, cut)
            if len(a) >= 3:
                low.append((a, tag))
            if len(b) >= 3:
                high.append((b, tag))
        if len(cut) < 3:
            raise ValueError("unresolved polyhedral plane intersection")
        ids = np.asarray(sorted(cut))
        q = np.array([self.points[i] for i in ids])
        q -= q.mean(axis=0)
        axis = np.eye(3)[np.argmin(abs(normal))]
        x = np.cross(axis, normal)
        y = np.cross(normal, x)
        cap = tuple(ids[np.argsort(np.arctan2(q @ y, q @ x))].tolist())
        low.append((cap, 0))
        high.append((cap[::-1], 0))
        return low, high


def unify(points, fragments, eps):
    """Unify multi-plane vertices only within the construction tolerance."""
    from scipy.spatial import cKDTree

    x = np.asarray(points)
    tree = cKDTree(x)
    idx = np.arange(len(x))
    for a, b in tree.query_pairs(eps, output_type="ndarray"):
        while idx[a] != a:
            a = idx[a]
        while idx[b] != b:
            b = idx[b]
        idx[max(a, b)] = min(a, b)
    while np.any(idx != idx[idx]):
        idx = idx[idx]
    if np.linalg.norm(x - x[idx], axis=1).max() > eps:
        raise ValueError("ambiguous coincident plane intersections")
    for k, rows in enumerate(fragments):
        fresh = []
        for face, tag in rows:
            f = tuple(dict.fromkeys(idx[list(face)].tolist()))
            if len(f) >= 3:
                fresh.append((f, tag))
        fragments[k] = fresh


def measures(p, parts):
    """Signed volume and first moment of each convex source fragment."""
    tris = []
    at = []
    for i, part in enumerate(parts):
        for f, _ in part:
            for j in range(1, len(f) - 1):
                tris.append((f[0], f[j], f[j + 1]))
                at.append(i)
    anchor = p[[part[0][0][0] for part in parts]]
    q = p[np.array(tris)] - anchor[at, None, :]
    d = np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2])) / 6
    vol = np.bincount(at, weights=d, minlength=len(parts))
    if not np.isfinite(vol).all() or (vol <= 0).any():
        raise ValueError("nonpositive cartesian or Voronoi volume fragment")
    moments = np.zeros_like(anchor)
    np.add.at(moments, at, d[:, None] * q.sum(axis=1) / 4)
    return vol, anchor + moments / vol[:, None]


def _connected(parts, colors):
    root = np.arange(len(parts))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    faces = {}
    for i, polygons in enumerate(parts):
        for f, tag in polygons:
            k = tuple(sorted(f))
            if k not in faces:
                faces[k] = (f, i, -1, tag)
            else:
                orig, j, other, label = faces[k]
                if j == i or other != -1 or label != tag or rotate(orig) != rotate(f[::-1]):
                    raise ValueError("inconsistent fragment face pairing")
                if colors[i] == colors[j] and not tag:
                    a, b = find(i), find(j)
                    root[max(a, b)] = min(a, b)
                faces[k] = (orig, j, i, tag)
    first, idx = np.unique([find(i) for i in range(len(parts))], return_inverse=True)
    return first, idx.ravel(), faces.values()


def _merge_coplanar(p, group):
    """Replace a coplanar, convex patch with its boundary loop when possible."""
    if len(group) < 2:
        return group
    edges = set()
    for f in group:
        for a, b in zip(f, f[1:] + f[:1]):
            if (b, a) in edges:
                edges.remove((b, a))
            else:
                edges.add((a, b))
    next_id = dict(edges)
    if len(next_id) < 3 or len(edges) != len(next_id):
        return group
    cycle = [min(next_id)]
    while len(cycle) < len(edges):
        if cycle[-1] not in next_id:
            return group
        cycle.append(next_id[cycle[-1]])
    if next_id.get(cycle[-1]) != cycle[0] or len(set(cycle)) != len(edges):
        return group
    q = p[cycle]
    z = q - q[0]
    normal = np.cross(z, np.roll(z, -1, axis=0)).sum(axis=0)
    magnitude = np.linalg.norm(normal)
    if not magnitude:
        return group
    normal /= magnitude
    span = np.ptp(q, axis=0).max()
    all_ids = list({v for f in group for v in f})
    if abs((p[all_ids] - q[0]) @ normal).max() > span * 1e-11:
        return group
    d = np.roll(q, -1, axis=0) - q
    turns = np.cross(np.roll(d, 1, axis=0), d) @ normal
    if turns.min() < -1e-12 * magnitude:
        return group
    return [tuple(cycle)]


def assemble(p, parts, owner, region, bins, *, combine=True, simplify=False):
    palette = (
        [(key, int(region[i])) for i, key in zip(owner, bins, strict=True)]
        if combine
        else list(range(len(parts)))
    )
    first, idx, pairs = _connected(parts, palette)
    rejected = set()
    if combine:
        candidate = [[] for _ in first]
        for f, i, j, _ in pairs:
            if j >= 0 and idx[i] == idx[j]:
                continue
            candidate[idx[i]].append(f)
            if j >= 0:
                candidate[idx[j]].append(f[::-1])
        for k, row in enumerate(candidate):
            try:
                _closed(row, "merged volume", sphere=True)
            except ValueError:
                rejected.add(k)
        if rejected:
            palette = [
                ("piece", k) if idx[k] in rejected else color for k, color in enumerate(palette)
            ]
            first, idx, pairs = _connected(parts, palette)
    records = defaultdict(list)
    for f, i, j, tag in pairs:
        left, right = int(idx[i]), int(idx[j]) if j >= 0 else -1
        if left == right:
            continue
        if j >= 0 and left > right:
            left, right = right, left
            f = f[::-1]
        records[left, right, tag].append(f)
    raw = []
    fixed = set()
    for link, group in records.items():
        # A trace may contain several facets at a sharp corner. Combining
        # is legal only in one supporting plane, without changing its tag.
        if simplify and combine and link[2] and len(group) > 1:
            patches = []
            for f in group:
                q = p[list(f)]
                u = q - q[0]
                n = np.cross(u, np.roll(u, -1, axis=0)).sum(axis=0)
                n /= np.linalg.norm(n)
                for base, normal, subset in patches:
                    if (
                        np.linalg.norm(n - normal) < 1.0e-10
                        and abs((q - base) @ normal).max() < np.ptp(q, axis=0).max() * 1.0e-10
                    ):
                        subset.append(f)
                        break
                else:
                    patches.append((q[0], n, [f]))
            pieces = [f for _, _, subset in patches for f in _merge_coplanar(p, subset)]
        else:
            pieces = _merge_coplanar(p, group) if combine and not link[2] else group
        for f in pieces:
            if link[2] and not simplify:
                fixed.update(f)
            else:
                q = p[list(f)]
                d = np.roll(q, -1, axis=0) - q
                prev = np.roll(d, 1, axis=0)
                turn = np.linalg.norm(np.cross(prev, d), axis=1)
                limit = 1.0e-11 * np.linalg.norm(prev, axis=1) * np.linalg.norm(d, axis=1)
                fixed.update(np.asarray(f)[turn > limit].tolist())
            raw.append((link, f))
    used = np.asarray(sorted(fixed))
    new = np.full(len(p), -1, dtype=np.int64)
    new[used] = np.arange(len(used))
    cells = [[] for _ in first]
    tags = {}
    for (i, j, tag), f in raw:
        face = tuple(int(new[v]) for v in f if new[v] >= 0)
        if len(face) < 3:
            raise ValueError("collapsed cut-cell face")
        cells[i].append(face)
        if j >= 0:
            cells[j].append(face[::-1])
        if tag:
            tags[tuple(sorted(face))] = tag
    obj = audit(p[used], cells, region[owner[first]], tags)
    return obj, first, idx, len(rejected)
