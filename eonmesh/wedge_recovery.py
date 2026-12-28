"""Recognize swept wall triangles in Tet4 connectivity without layer IDs."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .pyramid_quality import pyramid5_metrics
from .quality import _OUTWARD
from .schema import FLUID, WALL, keys, number
from .wedge_quality import _QUAD, _wedge_status


def settings(raw):
    cfg = dict(
        growth=1.0,
        max_angle_deg=45.0,
        min_normal_fraction=0.55,
        min_length_fraction=0.65,
        max_length_fraction=1.35,
        min_full_coverage=0.0,
        max_group_volume_error=0.25,
    )
    keys(raw, ("layers", "first_m"), cfg)
    cfg.update(raw)
    for k, v in cfg.items():
        if k != "layers":
            number(v, k, positive=k != "min_full_coverage")
    if (
        type(cfg["layers"]) is not int
        or not 1 <= cfg["layers"] <= 100
        or not 0.25 <= cfg["growth"] <= 4.0
        or not 0 < cfg["max_angle_deg"] < 90
        or not 0 <= cfg["min_full_coverage"] <= 1
        or not cfg["min_length_fraction"] <= 1 <= cfg["max_length_fraction"] <= 4
        or cfg["min_normal_fraction"] > 1
        or cfg["max_group_volume_error"] > 1
    ):
        raise ValueError("invalid tetrahedron recombination controls")
    return cfg


@dataclass
class Candidate:
    wall_id: int
    layer: int
    cells: tuple
    wedge: tuple
    min_cosine: float
    min_fraction: float
    score: float


class Recognition:
    def __init__(self, p, t, r, a, tags, cfg):
        self.p = p
        self.t = t
        self.a = a
        self.cfg = cfg
        self.trace = {tuple(sorted(f)): int(k) for f, k in zip(a.faces.tolist(), tags, strict=True)}
        self.wall = a.faces[tags == WALL]
        if not len(self.wall) or np.any(r[a.owners[tags == WALL]] != FLUID):
            raise ValueError("recombination requires oriented fluid wall triangles")
        if len(self.wall) * cfg["layers"] > 600000 or len(t) > 500000:
            raise ValueError("recombination search budget exceeded")
        self.links = defaultdict(list)
        for i in np.flatnonzero(r == FLUID).tolist():
            cell = t[i].tolist()
            for j, face in enumerate(_OUTWARD.tolist()):
                self.links[tuple(sorted(cell[h] for h in face))].append((i, cell[j]))
        self.cosine = np.cos(np.deg2rad(cfg["max_angle_deg"]))
        b, c, d = p[self.wall.T]
        self.normal = np.cross(c - b, d - b)
        self.area = np.linalg.norm(self.normal, axis=1) / 2
        self.normal /= 2 * self.area[:, None]

    def candidates(self):
        front = self.wall.tolist()
        current = list(range(len(front)))
        visited = set(self.wall.ravel())
        used = set()
        candidates = []
        for layer in range(1, self.cfg["layers"] + 1):
            expected = self.cfg["first_m"] * self.cfg["growth"] ** (layer - 1)
            if not np.isfinite(expected):
                raise ValueError("nonfinite nominal wall step")
            found = []
            for i in current:
                best = self._walk(i, front[i], used, visited, expected, layer)
                if best is not None:
                    found.append(best)
            current = []
            for item in sorted(found, key=lambda x: (x.score, x.wall_id)):
                if used.intersection(item.cells):
                    continue
                candidates.append(item)
                used.update(item.cells)
                visited.update(item.wedge[:3])
                front[item.wall_id] = list(item.wedge[:3])
                current.append(item.wall_id)
            if not current:
                break
        if not candidates:
            raise ValueError("no complete near-wall Tet4 triples at the requested size and angle")
        w = np.array([x.wedge for x in candidates])
        _, vol, bad = _wedge_status(self.p, w)
        old = self.a.volumes[np.array([x.cells for x in candidates])].sum(axis=1)
        bad |= abs(vol / old - 1.0) > self.cfg["max_group_volume_error"]
        return candidates, ~bad

    def _walk(self, i, base, used, visited, step, layer):
        cfg = self.cfg
        # One advancing vertex at a time. Each replacement face leads to
        # exactly one unused tetrahedron in a compatible three-cell sweep.
        stack = [(base, (), (), 1.0, np.inf, 0.0)]
        best = None
        while stack:
            face, active, cells, cosine, fraction, cost = stack.pop()
            if len(active) == 3:
                if best is None or cost < best.score:
                    best = Candidate(i, layer, cells, tuple(face + base), cosine, fraction, cost)
                continue
            link = self.links.get(tuple(sorted(face)), ())
            hits = [(k, v) for k, v in link if k not in used and k not in cells]
            if len(hits) != 1:
                continue
            k, v = hits[0]
            if v in visited or v in face:
                continue
            for j in range(3):
                if j in active:
                    continue
                d = self.p[base[j]] - self.p[v]
                size = float(np.linalg.norm(d))
                relative = size / step
                if not cfg["min_length_fraction"] <= relative <= cfg["max_length_fraction"]:
                    continue
                dot = float(d @ self.normal[i])
                if dot < self.cosine * size or dot < step * cfg["min_normal_fraction"]:
                    continue
                trial = face.copy()
                trial[j] = v
                merit = cost + 1.0 - dot / size + abs(np.log(relative))
                stack.append(
                    (
                        trial,
                        (*active, j),
                        (*cells, k),
                        min(cosine, dot / size),
                        min(fraction, dot / step),
                        float(merit),
                    )
                )
        return best

    def _side(self, item, q):
        """Resolve a prism side to two original triangles and their other cells."""
        pieces = []
        for ids in combinations(sorted(q), 3):
            link = self.links.get(ids, ())
            if not any(k in item.cells for k, _ in link):
                continue
            other = [(k, v) for k, v in link if k not in item.cells]
            pieces.append((ids, other[0] if other else None))
        if len(pieces) != 2:
            raise ValueError("invalid prism side triangulation")
        return pieces

    def close(self, items, active):
        # A disconnected remnant must remain tetrahedral unless a real
        # two-tet pyramid can match the exposed, unsplit quadrilateral.
        quads = [
            [tuple(item.wedge[j] for j in local) for local in _QUAD.tolist()] for item in items
        ]
        sides = [[self._side(item, q) for q in row] for item, row in zip(items, quads, strict=True)]
        passes = 0
        while True:
            passes += 1
            if not active.any():
                raise ValueError("no conforming wedge component after removing incompatible sides")
            if passes * len(items) > 12000000:
                raise ValueError("recombination closure budget exceeded")
            owner = np.full(len(self.t), -1, dtype=int)
            indices = np.flatnonzero(active).tolist()
            for i in indices:
                owner[list(items[i].cells)] = i
            live = {(items[k].wall_id, items[k].layer) for k in indices}
            reject = set()
            pyramids = []
            claimed = set()
            ports = {}
            for i in indices:
                item = items[i]
                if item.layer > 1 and (item.wall_id, item.layer - 1) not in live:
                    reject.add(i)
                    continue
                for q, side in zip(quads[i], sides[i], strict=True):
                    (f, one), (g, two) = side
                    if one is None and two is None:
                        if (
                            f not in self.trace
                            or g not in self.trace
                            or self.trace[f] == WALL
                            or self.trace[f] != self.trace[g]
                        ):
                            reject.add(i)
                            break
                        a, b, c, d = self.p[list(q)]
                        if (
                            abs(np.cross(b - a, c - a) @ (d - a))
                            > 1.0e-10 * np.ptp(self.p[list(q)], axis=0).max() ** 3
                        ):
                            reject.add(i)
                            break
                        ports[tuple(sorted(q))] = (f, g)
                        continue
                    if one is None or two is None:
                        reject.add(i)
                        break
                    (u, h), (v, k) = one, two
                    if owner[u] >= 0 or owner[v] >= 0:
                        j = owner[u]
                        if (
                            j < 0
                            or j != owner[v]
                            or not any(set(other) == set(q) for other in quads[j])
                        ):
                            reject.add(i)
                            break
                        continue
                    if h != k or u in claimed or v in claimed or u == v:
                        reject.add(i)
                        break
                    py = (*q, h)
                    try:
                        vol = pyramid5_metrics(self.p, np.asarray([py]))["volume"][0]
                    except ValueError:
                        reject.add(i)
                        break
                    if (
                        abs(vol / self.a.volumes[[u, v]].sum() - 1)
                        > self.cfg["max_group_volume_error"]
                    ):
                        reject.add(i)
                        break
                    claimed.update((u, v))
                    pyramids.append((py, (u, v), i))
            if not reject:
                return indices, pyramids, ports, passes
            active[list(reject)] = False
