"""Occupied-leaf octree with per-patch requests and facewise 2:1 balance."""

from collections import Counter

import numpy as np

from .schema import keys, number, vector


def settings(raw):
    keys(raw, ("origin_m", "size_m", "max_depth"), ("min_depth", "boundary_depth", "tags", "zones"))
    size = number(raw["size_m"], "root size_m")
    origin = vector(raw["origin_m"], "root origin_m")
    n = raw["max_depth"]
    low = raw.get("min_depth", 0)
    high = raw.get("boundary_depth", n)
    if (
        any(type(k) is not int for k in (low, high, n))
        or not 0 <= low <= high <= n
        or not 1 <= n <= 12
    ):
        raise ValueError("invalid octree depth interval")
    tags = raw.get("tags", [])
    if (
        not isinstance(tags, list)
        or any(type(k) is not int or k < 1 for k in tags)
        or len(set(tags)) != len(tags)
    ):
        raise ValueError("invalid octree tags")
    zones = raw.get("zones", [])
    if not isinstance(zones, list) or len(zones) > 256:
        raise ValueError("invalid octree zones")
    for z in zones:
        keys(z, ("center_m", "radius_m", "depth"))
        vector(z["center_m"], "zone center")
        number(z["radius_m"], "zone radius")
        if type(z["depth"]) is not int or not low <= z["depth"] <= n:
            raise ValueError("invalid refinement zone depth")
    return dict(
        origin_m=origin.tolist(),
        size_m=size,
        max_depth=n,
        min_depth=low,
        boundary_depth=high,
        tags=tags,
        zones=zones,
    )


def _adjacent(key):
    d, *q = key
    for axis in range(3):
        for direction in (-1, 1):
            coord = q.copy()
            coord[axis] += direction
            if 0 <= coord[axis] < 1 << d:
                yield axis, direction, (d, *coord)


def _unbalanced(leaves):
    """Look up just the ancestors of each same-level neighbor. No dense occupancy array."""
    split = set()
    jump = 0
    for key in leaves:
        d = key[0]
        for _, _, (_, x, y, z) in _adjacent(key):
            for shift in range(d + 1):
                other = (d - shift, x >> shift, y >> shift, z >> shift)
                if other in leaves:
                    jump = max(jump, shift)
                    if shift > 1:
                        split.add(other)
                    break
    return sorted(split), jump


def _propagate_edges(cache, parts):
    # Each coarse face can meet a refined face along an edge. Include the
    # breakpoints there, including breaks introduced by more than one level.
    mid = {}
    for (_, a, b), v in cache.items():
        if mid.setdefault((a, b), v) != v:
            raise ValueError("ambiguous octree edge subdivision")

    def chain(a, b, out):
        v = mid.get((min(a, b), max(a, b)))
        if v is None:
            out.append(b)
        else:
            chain(a, v, out)
            chain(v, b, out)

    for rows in parts:
        for j, (f, tag) in enumerate(rows):
            out = []
            for i, b in enumerate(f):
                chain(f[i - 1], b, out)
            if len(out) != len(f):
                rows[j] = tuple(out), tag


class _Tree:
    def __init__(self, cutter, cfg):
        self.cutter = cutter
        self.opts = cfg["octree"]
        self.n = self.opts["max_depth"]
        self.origin = np.array(self.opts["origin_m"])
        self.side = self.opts["size_m"]
        self.step = self.side / (1 << self.n)
        if (
            self.step < 100 * cutter.eps
            or np.max(np.abs(self.origin)) * np.finfo(float).eps > self.step * 1e-9
        ):
            raise ValueError("unresolved octree coordinates")
        delta = np.asarray(cutter.points) - self.origin
        if delta.min() < -cutter.eps or delta.max() > self.side + cutter.eps:
            raise ValueError("source is outside the octree root cube")
        self.tags = set(self.opts["tags"])
        if self.tags - set(cutter.labels.values()):
            raise ValueError("unknown octree boundary tag")
        self.zones = [
            (np.array(z["center_m"]), z["radius_m"], z["depth"]) for z in self.opts["zones"]
        ]
        self.tests = 0
        self.max_tests = cfg["max_plane_tests"]
        self.max_fragments = cfg["max_fragments"]
        self.count = len(cutter.cells)
        self.unit = np.eye(3)
        self.split = set()
        self.leaves = {(0, 0, 0, 0): [(k, cutter.tet(k)) for k in range(self.count)]}

    def _request(self, key):
        d, *q = key
        if d < self.opts["min_depth"]:
            return True
        if d < self.opts["boundary_depth"] and any(
            tag and (not self.tags or tag in self.tags)
            for _, rows in self.leaves[key]
            for _, tag in rows
        ):
            return True
        if self.zones:
            h = self.side / (1 << d)
            lower = self.origin + h * np.array(q)
            for x, r, depth in self.zones:
                if d < depth and np.linalg.norm(x - np.clip(x, lower, lower + h)) <= r:
                    return True
        return False

    def _planes(self, key):
        d, *q = key
        for axis in range(3):
            k = (2 * q[axis] + 1) << (self.n - d - 1)
            point = self.origin.copy()
            point[axis] += k * self.step
            yield (axis, k), point

    def _budget(self):
        self.tests += 1
        if self.tests > self.max_tests:
            raise ValueError("octree plane-test budget exceeded")

    def refine(self, key):
        d, *q = key
        pieces = self.leaves.pop(key)
        self.split.add(key)
        planes = list(self._planes(key))
        children = {}
        for parent, rows in pieces:
            stack = [((d + 1,), rows)]
            for (axis, k), point in planes:
                updated = []
                for prefix, part in stack:
                    self._budget()
                    low, high = self.cutter.split(part, (axis, k), point, self.unit[axis])
                    if low and high:
                        self.count += 1
                        if self.count > self.max_fragments:
                            raise ValueError("octree fragment budget exceeded")
                    if low:
                        updated.append(((*prefix, 2 * q[axis]), low))
                    if high:
                        updated.append(((*prefix, 2 * q[axis] + 1), high))
                stack = updated
            for child, fragment in stack:
                children.setdefault(child, []).append((parent, fragment))
        self.leaves.update(children)
        return list(children)

    def conform(self, key, parts):
        """Mirror a refined neighbor's plane cuts on the shared face only."""
        c = self.cutter
        d, *q = key
        for axis, sign, other in _adjacent(key):
            if other not in self.split:
                continue
            where = self.origin[axis] + (q[axis] + (sign == 1)) * (self.side / (1 << d))
            planes = [(t, v[t[0]]) for t, v in self._planes(other) if t[0] != axis]
            for _, rows in parts:
                new = []
                for f, tag in rows:
                    if any(abs(c.points[v][axis] - where) > c.eps for v in f):
                        new.append((f, tag))
                        continue
                    stack = [f]
                    for token, offset in planes:
                        updated = []
                        for poly in stack:
                            self._budget()
                            values = {v: c.points[v][token[0]] - offset for v in poly}
                            if max(values.values()) <= c.eps or min(values.values()) >= -c.eps:
                                updated.append(poly)
                                continue
                            dist = {v: t if abs(t) > c.eps else 0.0 for v, t in values.items()}
                            pair = c.clip_face(poly, token, dist, set())
                            updated.extend(h for h in pair if len(h) >= 3)
                        stack = updated
                    new.extend((h, tag) for h in stack)
                rows[:] = new


def partition(cutter, cfg):
    """Intersect only requested occupied leaves, then impose 2:1 face balance."""
    tree = _Tree(cutter, cfg)
    pending = list(tree.leaves)
    while pending:
        key = pending.pop()
        if tree._request(key):
            pending.extend(tree.refine(key))
    passes = 0
    while True:
        coarse, jump = _unbalanced(tree.leaves)
        if not coarse:
            break
        for key in coarse:
            tree.refine(key)
        passes += 1
    parts = []
    source = []
    keys_ = []
    for key, fragments in sorted(tree.leaves.items()):
        tree.conform(key, fragments)
        for k, rows in fragments:
            parts.append(rows)
            source.append(k)
            keys_.append(key)
    _propagate_edges(cutter.cache, parts)
    stats = Counter(k[0] for k in tree.leaves)
    info = dict(
        occupied_leaves=len(tree.leaves),
        split_boxes=len(tree.split),
        by_depth={str(k): v for k, v in sorted(stats.items())},
        max_face_level_difference=jump,
        balance_passes=passes,
    )
    return parts, np.asarray(source), keys_, tree.tests, info
