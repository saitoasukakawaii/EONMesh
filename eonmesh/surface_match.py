"""Closest points on Tri3 facets with an optional constraint on oriented normals."""

import numpy as np

from .spatial_order import box_levels

_BLOCK = 16384
_ANGLE_EPS = 1e-9


def project(x, y, *, points=False):
    """Distances and optional closest points on each paired target triangle.

    Project each source corner onto the target plane, clamp to a convex
    combination and also try each closed edge. Each resulting point really
    belongs to the same triangle, irrespective of nearest feature choices.
    """
    origin = y[:, :1]
    a, b = (y[:, 1:] - origin).transpose(1, 0, 2)
    u = x - origin
    normal = np.cross(a, b)
    d = np.einsum("ij,ij->i", normal, normal)
    t = np.einsum("nki,ni->nk", np.cross(u, b[:, None]), normal)
    s = np.einsum("nki,ni->nk", np.cross(a[:, None], u), normal)
    bary = np.stack((d[:, None] - t - s, t, s), axis=2)
    positive = np.maximum(bary, 0)
    total = positive.sum(axis=2, keepdims=True)
    weight = np.divide(positive, total, out=np.zeros_like(positive), where=total > 0)
    delta = u - weight @ (y - origin)
    best = np.einsum("nki,nki->nk", delta, delta)
    offset = delta if points else None
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e = y[:, j] - y[:, i]
        r = x - y[:, i, None]
        e2 = np.einsum("ni,ni->n", e, e)
        along = np.einsum("nki,ni->nk", r, e)
        lam = np.divide(along, e2[:, None], out=np.zeros_like(along), where=e2[:, None] > 0)
        delta = r - np.clip(lam, 0, 1)[:, :, None] * e[:, None]
        candidate = np.einsum("nki,nki->nk", delta, delta)
        if points:
            offset = np.where((candidate < best)[:, :, None], delta, offset)
        best = np.minimum(best, candidate)
    return np.sqrt(best), bary, x - offset if points else None


def _unit(x):
    a, b, c = x.transpose(1, 0, 2)
    raw = np.cross(b - a, c - a)
    length = np.linalg.norm(raw, axis=1)
    size = np.maximum(np.sum((b - a) ** 2, axis=1), np.sum((c - a) ** 2, axis=1))
    if not np.isfinite(length).all() or np.any(length <= 64 * np.finfo(float).eps * size):
        raise ValueError("unresolved surface normal on a degenerate triangle")
    return raw / length[:, None]


class NoMatch(ValueError):
    def __init__(self, owner, rows):
        self.rows = rows
        super().__init__(f"no normal-compatible target within deviation: source face {owner}")


class Match:
    """Restrict point queries and triangle covers to consistent normal directions."""

    def __init__(self, a, b, controls):
        self.source = _unit(a)
        self.target = _unit(b)
        self.xyz = b
        self.angle = controls["max_match_angle_deg"]
        self.threshold = self.angle + _ANGLE_EPS
        self.cosine = np.cos(np.radians(min(180.0, self.threshold)))
        self.index = None
        self.visits = 0
        self.budget = controls["max_search_nodes"]
        self.replaced = 0

    def angles(self, owners, faces):
        u, v = self.source[owners], self.target[faces]
        return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u * v).sum(axis=-1)))

    def _index(self):
        if self.index is None:
            low, high = self.xyz.min(axis=1), self.xyz.max(axis=1)
            # A second box bounds all target unit normals in each subtree.
            self.index = box_levels(
                np.stack([low, self.target], axis=1),
                np.stack([high, self.target], axis=1),
                (low + high) * 0.5,
            )
        return self.index

    def restrict(self, x, owners, d, ids, q, radius):
        """Repair inadmissible nearest faces in place for a batch of probes."""
        bad = np.flatnonzero(self.angles(owners, ids) > self.threshold)
        if not len(bad):
            return
        self.replaced += len(bad)
        points = x[bad]
        owner = owners[bad]
        normal = self.source[owner]
        order, levels = self._index()
        distance = np.full(len(bad), min(2.0, radius + 1e-12))
        target = np.full(len(bad), -1, dtype=np.int64)
        closest = np.empty_like(points)

        def descend(level, row, node):
            self.visits += len(row)
            if self.visits > self.budget:
                raise ValueError("surface normal search budget exhausted")
            lo, hi = levels[level]
            lower, upper = lo[node], hi[node]
            delta = np.maximum(
                0.0, np.maximum(lower[:, 0] - points[row], points[row] - upper[:, 0])
            )
            spatial = np.sum(delta * delta, axis=1) <= (distance[row] + 1e-12) ** 2
            n = normal[row]
            possible = np.maximum(n * lower[:, 1], n * upper[:, 1]).sum(axis=1)
            keep = spatial & (possible >= self.cosine - 1e-12)
            if not keep.any():
                return
            row, node = row[keep], node[keep]
            if level:
                children = (node[:, None] * 2 + [0, 1]).ravel()
                valid = children < len(levels[level - 1][0])
                rows = np.repeat(row, 2)[valid]
                children = children[valid]
                for k in range(0, len(rows), _BLOCK):
                    descend(level - 1, rows[k : k + _BLOCK], children[k : k + _BLOCK])
                return
            face = order[node]
            valid = self.angles(owner[row], face) <= self.threshold
            if not valid.any():
                return
            face, row = face[valid], row[valid]
            value, _, point = project(points[row, None], self.xyz[face], points=True)
            value = value[:, 0]
            # Resolve ties by the original face ID, including ties across batches.
            sort = np.lexsort((face, value, row))
            take = sort[np.r_[True, np.diff(row[sort]) != 0]]
            r, f, v = row[take], face[take], value[take]
            better = (v < distance[r]) | ((v == distance[r]) & ((target[r] < 0) | (f < target[r])))
            rows = r[better]
            distance[rows] = v[better]
            target[rows] = f[better]
            closest[rows] = point[take[better], 0]

        descend(len(levels) - 1, np.arange(len(bad)), np.zeros(len(bad), dtype=np.int64))
        if (target < 0).any():
            i = owner[np.flatnonzero(target < 0)[0]]
            raise NoMatch(i, bad[target < 0])
        d[bad] = distance
        ids[bad] = target
        q[bad] = closest
