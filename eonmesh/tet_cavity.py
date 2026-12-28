"""Bounded retriangulation of Tet4 cavities by matching an oriented triangular front."""

from collections import defaultdict, deque
from itertools import combinations

import numpy as np

from . import cavity
from .quality import _OUTWARD, _tet_face_order
from .tet_star import edge_sets


def _cycle(t):
    k = t.index(min(t))
    return t[k:] + t[:k]


def _back(f):
    return f[0], f[2], f[1]


def _faces(t):
    a, b, c, d = t
    return (_cycle((b, c, d)), _cycle((a, d, c)), _cycle((a, b, d)), _cycle((a, c, b)))


def _skin(old):
    pending = set()
    for row in old.tolist():
        for f in _faces(row):
            if _back(f) in pending:
                pending.remove(_back(f))
            else:
                pending.add(f)
    return pending


class Neighborhood:
    def __init__(self, p, t, r, a):
        self.p = p
        self.t = t
        self.r = r
        self.quality = a.mean_ratio
        self.locked = set.union(*edge_sets(a))
        self.edges = defaultdict(list)
        self.faces = set()
        for i, row in enumerate(t.tolist()):
            nodes = sorted(row)
            self.faces.update(combinations(nodes, 3))
            for e in combinations(nodes, 2):
                self.edges[e].append(i)
        self.adj = np.full((len(t), 4), -1, dtype=int)
        order, pair = _tet_face_order(t)
        i, j = order[:-1][pair], order[1:][pair]
        same = r[i // 4] == r[j // 4]
        self.adj.ravel()[i[same]] = j[same] // 4
        self.adj.ravel()[j[same]] = i[same] // 4

    def groups(self, seed):
        # Cover a whole internal edge first. Grow by complete face neighbors
        # even when accepting only one elementary flip would lower quality.
        todo = deque()
        for e in combinations(sorted(self.t[seed].tolist()), 2):
            ids = self.edges[e]
            if e not in self.locked and 3 <= len(ids) <= 10 and np.all(self.r[ids] == self.r[seed]):
                todo.append(tuple(ids))
        todo.append(tuple(sorted([seed, *self.adj[seed][self.adj[seed] >= 0].tolist()])))
        seen = set()
        while todo:
            group = todo.popleft()
            if group in seen:
                continue
            seen.add(group)
            nodes = np.unique(self.t[list(group)])
            if len(nodes) > 9 or len(group) > 10:
                continue
            if len(group) >= 3:
                yield list(group)
            for j in np.unique(self.adj[list(group)]).tolist():
                if j >= 0 and j not in group:
                    todo.append(tuple(sorted((*group, j))))

    def options(self, old, minimum):
        nodes = np.unique(old).tolist()
        edges = {e for row in old.tolist() for e in combinations(sorted(row), 2)}
        faces = {tuple(sorted(f)) for f in old[:, _OUTWARD].reshape(-1, 3).tolist()}
        allowed = {e for e in combinations(nodes, 2) if e not in self.edges or e in edges}
        good = {
            f
            for f in combinations(nodes, 3)
            if (f not in self.faces or f in faces) and all(e in allowed for e in combinations(f, 2))
        }
        candidates = [
            c for c in combinations(nodes, 4) if all(f in good for f in combinations(c, 3))
        ]
        if not candidates:
            return {}
        cells = cavity.oriented(self.p, candidates)
        x = self.p[cells]
        u, v, w = (x[:, 1:] - x[:, :1]).transpose(1, 0, 2)
        jac = np.einsum("ij,ij->i", np.cross(u, v), w)
        # Six-edge squared length sum, expressed about the cell centroid.
        norm = 4.0 * ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=(1, 2))
        ratio = 12.0 * np.cbrt(jac * 0.5) ** 2 / norm
        inside = (jac > 1e-12 * np.ptp(x, axis=1).max(axis=1) ** 3) & (ratio >= minimum)
        options = defaultdict(list)
        for i in np.flatnonzero(inside).tolist():
            cell = tuple(cells[i].tolist())
            f = _faces(cell)
            for face in f:
                options[face].append((float(ratio[i]), cell, f))
        return options

    def fill(self, ids, floor):
        old = self.t[ids]
        shell = _skin(old)
        # Keep all old vertices and require one closed sphere.
        nodes = {v for f in shell for v in f}
        if nodes != set(old.ravel()) or len(shell) != 2 * len(nodes) - 4:
            return None
        quality = self.quality[ids]
        options = self.options(old, max(floor, float(quality.min()) + 1.0e-12))
        if not options or any(f not in options for f in shell):
            return None
        average = quality.mean()
        nodes = 0
        best = None

        def visit(front, sealed, chosen, score, total):
            nonlocal nodes, best
            nodes += 1
            if nodes > 256 or len(chosen) > 16 or (best is not None and score < best[0]):
                return
            if not front:
                if total / len(chosen) < average - 1e-12:
                    return
                trial = (score, total / len(chosen), chosen)
                if best is None or trial[:2] > best[:2]:
                    best = trial
                return
            key = min(front, key=lambda x: (len(options.get(x, ())), x))
            for q, cell, faces in sorted(options.get(key, ()), reverse=True):
                if any(f in sealed or _back(f) in sealed or _back(f) in front for f in faces):
                    continue
                hit = front.intersection(faces)
                opened = {_back(f) for f in faces if f not in hit}
                if any(f not in options for f in opened):
                    continue
                visit(
                    (front - hit) | opened, sealed | hit, chosen + [cell], min(score, q), total + q
                )

        visit(shell, set(), [], 1.0, 0.0)
        if best is None:
            return None
        new = np.asarray(best[2], dtype=int)
        gain = cavity.admissible(self.p, old, new, floor)
        if gain is None:
            return None
        return gain, new


def improve(p, t, r, a, cfg):
    graph = Neighborhood(p, t, r, a)
    poor = np.flatnonzero(a.mean_ratio < cfg["target"])
    queue = poor[np.argsort(a.mean_ratio[poor], kind="stable")[: cfg["search"]]]
    used = set()
    keep = np.ones(len(t), bool)
    blocks = []
    regions = []
    history = []
    attempts = 0
    for seed in queue:
        if used.intersection(t[seed]):
            continue
        best = None
        for num, ids in enumerate(graph.groups(int(seed))):
            if num >= 64 or attempts >= cfg["search"] * 12:
                break
            if used.intersection(t[ids].ravel()):
                continue
            attempts += 1
            result = graph.fill(ids, cfg["floor"])
            if result is not None:
                gain, new = result
                if best is None or gain > best[0]:
                    best = gain, new, ids
                if a.mean_ratio[ids].min() + gain >= cfg["target"]:
                    break
        if best is None:
            continue
        gain, new, ids = best
        keep[ids] = False
        used.update(t[ids].ravel())
        blocks.append(new)
        regions.append(np.full(len(new), r[seed], dtype=r.dtype))
        history.append(
            dict(
                kind="cavity",
                old_cells=t[ids].tolist(),
                new_cells=new.tolist(),
                region=int(r[seed]),
                min_gain=float(gain),
            )
        )
        if len(history) >= cfg["max_edits"]:
            break
    if not history:
        return t, r, history
    return np.vstack([t[keep], *blocks]), np.concatenate([r[keep], *regions]), history
