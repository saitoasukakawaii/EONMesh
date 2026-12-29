"""Interior singular edges of a conforming Hex8 mesh and network fairing."""

from dataclasses import dataclass

import numpy as np

from . import hex_variational as hv
from .hex_quality import FACES


def edge_keys(x, y):
    return (np.minimum(x, y).astype(np.int64) << 32) | np.maximum(x, y).astype(np.int64)


def _exterior(c):
    faces = c[:, FACES].reshape(-1, 4)
    order = np.sort(faces, axis=1)
    _, i, count = np.unique(order, axis=0, return_index=True, return_counts=True)
    if (count > 2).any():
        raise ValueError("Nonmanifold Hex8 surface")
    return faces[i[count == 1]]


@dataclass
class Network:
    edges: np.ndarray
    valence: np.ndarray
    degree: np.ndarray
    on_surface: np.ndarray
    keys: np.ndarray
    counts: np.ndarray
    boundary: np.ndarray

    def chains(self):
        """Ordered maximal paths and closed loops between anchors or junctions."""
        neighbors = {}
        for i, (a, b) in enumerate(self.edges):
            neighbors.setdefault(int(a), []).append((int(b), i))
            neighbors.setdefault(int(b), []).append((int(a), i))
        seen = np.zeros(len(self.edges), bool)

        def anchor(i):
            return self.degree[i] != 2 or self.on_surface[i]

        def walk(i, j, k):
            path = [i, j]
            seen[k] = True
            while not anchor(j):
                a, b = neighbors[j]
                j, k = b if a[1] == k else a
                if seen[k]:
                    break
                seen[k] = True
                path.append(j)
            return np.array(path, dtype="i4")

        for i, adj in neighbors.items():
            if anchor(i):
                for j, k in adj:
                    if not seen[k]:
                        yield walk(i, j, k)
        for k in np.flatnonzero(~seen):
            if not seen[k]:
                yield walk(*map(int, self.edges[k]), int(k))

    def describe(self, points):
        n = 0
        loops = 0
        for path in self.chains():
            n += 1
            loops += int(path[0] == path[-1])
        val, cnt = np.unique(self.valence, return_counts=True)
        a, b = self.edges.T
        return dict(
            interior_singular_edges=len(a),
            valences={str(k): int(v) for k, v in zip(val, cnt)},
            singular_vertices=int(np.count_nonzero(self.degree)),
            branch_vertices=int((self.degree > 2).sum()),
            chains=n,
            loops=loops,
            length_mm=float(np.linalg.norm(points[a] - points[b], axis=1).sum()),
            irregularity=int(((self.valence.astype(np.int64) - 4) ** 2).sum()),
        )

    def query(self, pairs):
        x, y = np.asarray(pairs, dtype=np.int64).T
        keys = edge_keys(x, y)
        idx = np.searchsorted(self.keys, keys)
        if np.any(idx >= len(self.keys)) or np.any(self.keys[idx] != keys):
            raise ValueError("Unknown network edge")
        return self.counts[idx], self.boundary[idx]


def network(points, cells, faces=None):
    """Extract interior edges of valence other than 4. Exclude exterior creases.

    Supply all outward Quad4s to avoid collecting the complete face list on
    very large meshes. Boundary vertices are still endpoints of interior edges.
    """
    v, c = hv.arrays(points, cells)
    f = _exterior(c) if faces is None else np.asarray(faces)
    if (
        f.ndim != 2
        or f.shape[1] != 4
        or f.dtype.kind not in "iu"
        or not len(f)
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Expected exterior Quad4s")
    all_keys = np.empty((12, len(c)), np.int64)
    for j, (a, b) in enumerate(hv.EDGES):
        all_keys[j] = edge_keys(c[:, a], c[:, b])
    all_keys = all_keys.ravel()
    all_keys.sort()
    first = np.r_[0, np.flatnonzero(all_keys[1:] != all_keys[:-1]) + 1]
    keys = all_keys[first]
    counts = np.diff(np.r_[first, len(all_keys)]).astype("i4")
    del all_keys, first
    rim, r_count = np.unique(edge_keys(f, np.roll(f, 1, axis=1)), return_counts=True)
    idx = np.searchsorted(keys, rim)
    if np.any(r_count != 2) or np.any(idx >= len(keys)) or np.any(keys[idx] != rim):
        raise ValueError("Invalid exterior edge set")
    boundary = np.zeros(len(keys), bool)
    boundary[idx] = True
    on_surface = np.zeros(len(v), bool)
    on_surface[f] = True
    use = ~boundary & (counts != 4)
    k = keys[use]
    edges = np.column_stack((k >> 32, k & 0xFFFFFFFF)).astype("i4")
    degree = np.bincount(edges.ravel(), minlength=len(v)).astype("i4")
    if np.any(counts[use] < 3):
        raise ValueError("Incomplete interior edge star")
    return Network(edges, counts[use], degree, on_surface, keys, counts, boundary)


def fair(
    points,
    cells,
    net,
    free,
    *,
    iterations=8,
    relaxation=0.45,
    trust=0.18,
    levels=None,
    mode="each",
    threads=1,
):
    """Reduce the bending of singular paths without moving junctions or ends.

    A weighted chord stencil uses the two incident lengths. Its companion
    transpose supplies the full bending gradient, not just a Laplace step.
    The reference weights are held fixed while minimizing. The independent
    guard checks the final displacement against every affected Hex8.
    """
    from .hex_guard import guard

    v, c = hv.arrays(points, cells, threads)
    free = np.asarray(free)
    if (
        free.shape != (len(v),)
        or free.dtype.kind != "b"
        or net.degree.shape != free.shape
        or type(iterations) is not int
        or not 0 <= iterations <= 1000
        or not 0 < relaxation < 1.0
        or not 0 < trust < 1.0
    ):
        raise ValueError("Invalid smoothing inputs")
    if levels is not None:
        levels = np.asarray(levels)
        if levels.shape != (len(c),) or levels.dtype.kind not in "iu" or levels.min() < 0:
            raise ValueError("Invalid layer labels")
        free = free.copy()
        free[c[levels > 0]] = False
    ids = np.flatnonzero((net.degree == 2) & ~net.on_surface & free)
    info = dict(movable_nodes=len(ids), iterations=0, accepted_nodes=0)
    if not len(ids) or not iterations:
        return v.copy(), info
    a, b = net.edges.T
    source = np.r_[a, b]
    parents = np.r_[b, a][np.argsort(source, kind="stable")]
    starts = np.cumsum(net.degree, dtype=np.int64) - net.degree
    u, w = parents[starts[ids]], parents[starts[ids] + 1]
    active, loc = np.unique(np.r_[ids, u, w], return_inverse=True)
    r, s, t = loc.reshape(3, -1)
    x = v[active]
    y = x.copy()

    def length(d):
        return np.linalg.norm(d, axis=1)

    left = length(x[r] - x[s])
    right = length(x[r] - x[t])
    if not min(left.min(), right.min()) > 0:
        raise ValueError("Collapsed singular edge")
    scale = 2.0 / (left + right)
    coef = np.stack((scale, -scale * right / (left + right), -scale * left / (left + right)))

    def residual(z):
        return (z[s] - z[r]) * coef[1, :, None] + (z[t] - z[r]) * coef[2, :, None]

    def bending(z):
        return float((residual(z) ** 2).sum())

    limit = np.minimum(left, right) * trust
    diag = np.bincount(loc, weights=coef.ravel() ** 2, minlength=len(x))
    initial = best = bending(x)
    for j in range(iterations):
        g = np.zeros_like(y)
        rr = residual(y)
        for k, i in enumerate((r, s, t)):
            np.add.at(g, i, coef[k, :, None] * rr)
        delta = -relaxation * g[r] / diag[r, None]
        for _ in range(12):
            z = y.copy()
            d = y[r] + delta - x[r]
            z[r] = x[r] + d * np.minimum(1.0, limit / np.maximum(1.0e-30, length(d)))[:, None]
            trial = bending(z)
            if trial < best - 1.0e-15:
                break
            delta *= 0.5
        else:
            break
        best, y = trial, z
        info["iterations"] = j + 1
    out = v.copy()
    out[active] = y
    out, accepted = guard(v, out, c, levels, mode=mode, threads=threads)
    final = bending(out[active])
    info.update(before=initial, proposal=best, acceptance=accepted)
    if final >= initial:
        info.update(after=initial, status="unchanged")
        return v.copy(), info
    info.update(after=final, accepted_nodes=accepted["accepted_nodes"], status="improved")
    return out, info
