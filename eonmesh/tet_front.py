"""Advance interior points off protected triangular traces into visible Tet4 cavities."""

from itertools import combinations

import numpy as np

from .cavity import admissible
from .quality import _OUTWARD, _metrics, _tet_face_order
from .tet_cavity import _skin


def _neighbors(t, r):
    adj = np.full((len(t), 4), -1, dtype=np.int64)
    order, paired = _tet_face_order(t)
    left, right = order[:-1][paired], order[1:][paired]
    side = r[left // 4] == r[right // 4]
    adj.ravel()[left[side]] = right[side] // 4
    adj.ravel()[right[side]] = left[side] // 4
    return adj


class Front:
    def __init__(self, p, t, r, a):
        self.p = p
        self.t = t
        self.a = a
        self.regions = r
        self.adj = _neighbors(t, r)
        q = p[t]
        c = q[:, 0]
        delta = q[:, 1:] - c[:, None]
        rhs = 0.5 * (delta * delta).sum(axis=2)
        try:
            u = np.linalg.solve(delta, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError as exc:
            raise ValueError("unresolved Tet4 circumsphere") from exc
        self.centers = c + u
        self.radii = (u * u).sum(axis=1)
        self.mean = {i: a.mean_ratio[r == i].mean() for i in np.unique(r)}
        self.normals = np.empty((len(q), 4, 3))
        self.first = q[:, _OUTWARD[:, 0]]
        for i, (a0, b, c0) in enumerate(_OUTWARD):
            self.normals[:, i] = np.cross(q[:, b] - q[:, a0], q[:, c0] - q[:, a0])

    def _grow(self, seed, point, factor):
        """Front must be visible in its entirety. Do not cross a material interface."""
        pending = [seed]
        seen = set()
        while pending:
            i = pending.pop()
            if i in seen:
                continue
            seen.add(i)
            if len(seen) > 64:
                return None
            outside = np.einsum("ij,ij->i", point - self.first[i], self.normals[i]) >= 0
            for cross, j in zip(outside, self.adj[i], strict=True):
                if j < 0:
                    if cross:
                        return None
                    continue
                if j in seen:
                    continue
                u = point - self.centers[j]
                if cross or u @ u < self.radii[j] * factor**2:
                    pending.append(int(j))
        return sorted(seen)

    def _starts(self, seed):
        sides = np.flatnonzero(self.adj[seed] < 0).tolist()
        for k in range(len(sides), 0, -1):
            for subset in combinations(sides, k):
                ids = list(subset)
                wall = self.p[self.t[seed, _OUTWARD[ids]]]
                v = -self.normals[seed, ids].sum(axis=0)
                length = np.linalg.norm(v)
                if length == 0:
                    continue
                center = wall.mean(axis=(0, 1))
                step = np.linalg.norm(np.roll(wall, 1, axis=1) - wall, axis=2).mean() * v / length
                for fraction in (0.55, 0.8, 0.38, 0.25):
                    yield center + step * fraction

    def candidate(self, seed, used, cfg):
        # Store only trial coordinates for local metric evaluation.
        best = None
        score = (self.a.mean_ratio[seed] + 1e-12, -np.inf)
        mean = self.mean[self.regions[seed]]
        for point in self._starts(seed):
            tried = set()
            for factor in (1.0, 0.85, 0.7):
                ids = self._grow(seed, point, factor)
                if not ids or tuple(ids) in tried:
                    continue
                tried.add(tuple(ids))
                old = self.t[ids]
                if used.intersection(old.ravel()):
                    continue
                faces = sorted(_skin(old))
                nodes = {i for f in faces for i in f}
                if nodes != set(old.ravel()) or len(faces) != 2 * len(nodes) - 4:
                    continue
                vi, idx = np.unique(np.asarray(faces), return_inverse=True)
                cells = np.column_stack((np.full(len(faces), len(vi)), idx.reshape(-1, 3)))
                try:
                    _, q = _metrics(np.vstack((self.p[vi], point)), cells)
                except ValueError:
                    continue
                before = self.a.mean_ratio[ids]
                if (
                    q.min() < cfg["floor"]
                    or q.min() <= before.min() + 1e-12
                    or q.mean() < before.mean() - 1e-12
                    or (q - mean).sum() < (before - mean).sum() - 1.0e-12
                ):
                    continue
                merit = (float(q.min()), float(q.mean()))
                if merit > score:
                    score = merit
                    best = point, ids, faces
        return best


def improve(p, t, r, a, cfg):
    front = Front(p, t, r, a)
    poor = np.flatnonzero((a.mean_ratio < cfg["target"]) & (front.adj < 0).any(axis=1))
    queue = poor[np.argsort(a.mean_ratio[poor], kind="stable")[: cfg["search"]]]
    used = set()
    keep = np.ones(len(t), dtype=bool)
    blocks = []
    regions = []
    history = []
    added = []
    coords = set(map(tuple, p.tolist()))
    for seed in queue:
        if used.intersection(t[seed]):
            continue
        result = front.candidate(int(seed), used, cfg)
        if result is None:
            continue
        point, ids, faces = result
        if tuple(point) in coords:
            continue
        index = len(p) + len(added)
        cells = np.column_stack((np.full(len(faces), index), faces))
        trial = np.vstack((p, np.asarray([*added, point])))
        gain = admissible(trial, t[ids], cells, cfg["floor"])
        if gain is None:
            continue
        keep[ids] = False
        blocks.append(cells)
        regions.append(np.full(len(cells), r[seed], dtype=r.dtype))
        coords.add(tuple(point))
        added.append(point)
        used.update(t[ids].ravel())
        history.append(
            dict(
                kind="front",
                old_cells=t[ids].tolist(),
                new_cells=cells.tolist(),
                point=point.tolist(),
                region=int(r[seed]),
                min_gain=float(gain),
            )
        )
        if len(added) >= cfg["max_edits"]:
            break
    if not added:
        return p, t, r, history
    return (
        np.vstack((p, added)),
        np.vstack([t[keep], *blocks]),
        np.concatenate([r[keep], *regions]),
        history,
    )
