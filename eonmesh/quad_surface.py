"""Pair triangles of a tagged physical surface without crossing locked edges."""

from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np

from .bundle_io import _hash
from .connectivity import TRI_EDGES, incidence
from .mesh_archive import publish, replay
from .partition import _load
from .schema import WALL, keys, load_json, number


@dataclass(frozen=True)
class Candidates:
    faces: np.ndarray
    quads: np.ndarray
    quality: np.ndarray
    warp: np.ndarray

    def select(self, ids):
        return Candidates(self.faces[ids], self.quads[ids], self.quality[ids], self.warp[ids])


def settings(options):
    cfg = dict(
        min_quality=0.35,
        max_warp_deg=12.0,
        protected_edges=[],
        min_coverage=0.0,
        matching="augment",
        max_pairs=200000,
    )
    keys(options, (), cfg)
    cfg.update(options)
    for k, limit in (("min_quality", 1), ("max_warp_deg", 90), ("min_coverage", 1)):
        value = number(cfg[k], k, positive=False)
        if not 0 <= value <= limit:
            raise ValueError(f"{k} out of range")
        cfg[k] = value
    if (
        cfg["matching"] not in ("augment", "optimal")
        or type(cfg["max_pairs"]) is not int
        or not 1 <= cfg["max_pairs"] <= 1000000
    ):
        raise ValueError("invalid pairing method or candidate budget")
    edges = cfg["protected_edges"]
    if not isinstance(edges, list) or any(
        not isinstance(edge, list)
        or len(edge) != 2
        or edge[0] == edge[1]
        or any(type(i) is not int or i < 0 for i in edge)
        for edge in edges
    ):
        raise ValueError("protected_edges must contain pairs of distinct zero-based node IDs")
    canonical = sorted(sorted(edge) for edge in edges)
    if any(x == y for x, y in zip(canonical, canonical[1:])):
        raise ValueError("duplicate protected edge")
    cfg["protected_edges"] = canonical
    return cfg


def shape(x):
    """Worst projected corner quality and maximum normal angle across either diagonal."""
    e = np.roll(x, -1, axis=1) - x
    tangent = np.roll(e, 1, axis=1)
    n = np.cross(tangent, e)
    total = n.sum(axis=1)
    scale = np.linalg.norm(total, axis=1)
    normal = total / np.where(scale > 0, scale, 1)[:, None]
    area = np.einsum("ijk,ik->ij", n, normal)
    length = np.sum(e * e, axis=2)
    quality = (2 * area / np.maximum(length + np.roll(length, 1, axis=1), 1.0e-300)).min(axis=1)
    unit = n / np.maximum(np.linalg.norm(n, axis=2), 1.0e-300)[:, :, None]
    # The two pairs of opposite corner normals represent the two possible splits.
    cos = np.sum(unit[:, :2] * unit[:, 2:], axis=2)
    sin = np.linalg.norm(np.cross(unit[:, :2], unit[:, 2:]), axis=2)
    warp = np.degrees(np.arctan2(sin, cos)).max(axis=1)
    return quality, warp


def candidates(points, faces, cfg):
    """A candidate has ordered corners (a,d,b,c) and source diagonal (a,b)."""
    if not len(faces):
        raise ValueError("missing wall triangles")
    raw, order, _, starts, counts = incidence(faces, TRI_EDGES)
    if (counts > 2).any():
        raise ValueError("nonmanifold wall edge")
    both = starts[counts == 2]
    if len(both) > cfg["max_pairs"]:
        raise ValueError("wall exceeds max_pairs")
    if cfg["protected_edges"]:
        locked = {tuple(edge) for edge in cfg["protected_edges"]}
        all_edges = {tuple(sorted(row)) for row in raw[order[starts]].tolist()}
        if locked - all_edges:
            raise ValueError("protected edge not found on the wall")
        both = both[[tuple(sorted(q)) not in locked for q in raw[order[both]].tolist()]]
    left, right = order[both], order[both + 1]
    if not np.array_equal(raw[left], raw[right, ::-1]):
        raise ValueError("wall edge orientation differs")
    pair = np.column_stack((left // 3, right // 3))
    a, b = raw[left].T
    c = faces[left // 3, (left + 2) % 3]
    d = faces[right // 3, (right + 2) % 3]
    q = np.column_stack((a, d, b, c))
    quality, warp = shape(points[q])
    ok = (quality > 0) & (quality >= cfg["min_quality"]) & (warp <= cfg["max_warp_deg"] + 1.0e-10)
    return Candidates(pair, q, quality, warp).select(ok), int(np.count_nonzero(counts == 2))


def _augment(n, pairs, weights):
    """Deterministic maximal matching followed by length-three augmenting paths."""
    order = np.argsort(-weights, kind="stable")
    matched = np.full(n, -1)
    adjacent = [[] for _ in range(n)]
    for idx in order:
        i, j = pairs[idx]
        adjacent[i].append((j, idx))
        adjacent[j].append((i, idx))
        if matched[i] < 0 and matched[j] < 0:
            matched[i] = matched[j] = idx
    for a in np.flatnonzero(matched < 0):
        if matched[a] >= 0:
            continue
        choice = None
        for b, ab in adjacent[a]:
            old = matched[b]
            if old < 0:
                continue
            u, v = pairs[old]
            c = u if b == v else v
            for d, cd in adjacent[c]:
                if a == d or matched[d] >= 0:
                    continue
                trial = (weights[ab] + weights[cd] - weights[old], -ab, -cd)
                if choice is None or trial > choice:
                    choice = trial
        if choice is not None:
            _, neg_ab, neg_cd = choice
            matched[pairs[-neg_ab]] = -neg_ab
            matched[pairs[-neg_cd]] = -neg_cd
    return np.unique(matched[matched >= 0])


def _optimal(n, pairs, weights):
    """Exact cardinality first and total shape second, including odd cycles."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    m = len(pairs)
    if m > 20000:
        raise ValueError("optimal pairing limited to 20000 edges, use augment")
    matrix = csc_matrix((np.ones(2 * m), (pairs.ravel(), np.repeat(np.arange(m), 2))), shape=(n, m))
    result = milp(
        -(n + 1 + weights),
        integrality=np.ones(m),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, 0, 1),
        options={"mip_rel_gap": 0.0, "time_limit": 60.0},
    )
    if not result.success or result.x is None or np.max(abs(result.x - np.rint(result.x))) > 1e-6:
        raise ValueError("optimal wall pairing was not resolved, use augment")
    return np.flatnonzero(result.x > 0.5)


def match(n, trial, cfg):
    ids = np.empty(0, dtype=int)
    if len(trial.faces):
        method = _optimal if cfg["matching"] == "optimal" else _augment
        ids = method(n, trial.faces, trial.quality)
    chosen = trial.select(ids)
    taken = chosen.faces.ravel()
    if len(np.unique(taken)) != len(taken):
        raise ValueError("overlapping triangle pairs")
    if len(taken) / n < cfg["min_coverage"]:
        raise ValueError("insufficient quadrilateral coverage")
    return chosen, np.setdiff1d(np.arange(n), taken)


def summary(points, faces, chosen, left, edges, eligible):
    x, y, z = points[faces.T]
    area = np.linalg.norm(np.cross(y - x, z - x), axis=1) / 2
    return dict(
        source_triangles=len(faces),
        quad4=len(chosen.faces),
        tri3=len(left),
        paired_fraction=2 * len(chosen.faces) / len(faces),
        paired_area_fraction=float(area[chosen.faces.ravel()].sum() / area.sum()),
        internal_edges=edges,
        eligible_pairs=eligible,
        min_quad_quality=float(chosen.quality.min()) if len(chosen.faces) else None,
        max_warp_deg=float(chosen.warp.max()) if len(chosen.faces) else None,
    )


def surface_view(points, faces, chosen, left):
    ids = np.unique(faces)
    blocks = []
    data = {
        k: []
        for k in (
            "BoundaryID",
            "TriangleA",
            "TriangleB",
            "CornerQuality",
            "WarpDeg",
            "SurfaceNodes",
        )
    }

    def add(name, cells, a, b, q, w):
        if not len(cells):
            return
        blocks.append((name, np.searchsorted(ids, cells)))
        for k, v in zip(
            data,
            (np.full(len(cells), WALL), a, b, q, w, np.full(len(cells), cells.shape[1])),
            strict=True,
        ):
            data[k].append(v)

    add(
        "triangle",
        faces[left],
        left,
        np.full(len(left), -1),
        np.zeros(len(left)),
        np.zeros(len(left)),
    )
    add("quad", chosen.quads, *chosen.faces.T, chosen.quality, chosen.warp)
    return meshio.Mesh(points[ids], blocks, point_data={"GlobalNodeID": ids}, cell_data=data)


def _compute(source, options):
    source = Path(source)
    cfg = settings(options)
    digest = _hash(source / "manifest.json")
    p, _, _, a, tags, _ = _load(source)
    faces = a.faces[tags == WALL]
    trial, edges = candidates(p, faces, cfg)
    chosen, left = match(len(faces), trial, cfg)
    report = summary(p, faces, chosen, left, edges, len(trial.faces))
    report.update(format=1, settings=cfg, source_manifest_sha256=digest)
    if _hash(source / "manifest.json") != digest:
        raise ValueError("source changed during surface pairing")
    arrays = dict(
        wall_triangles=faces,
        paired=chosen.faces,
        unpaired=left,
        quads=chosen.quads,
        boundary_ids=np.flatnonzero(tags == WALL),
    )
    return {"wall.vtu": surface_view(p, faces, chosen, left)}, {"pairs.npz": arrays}, report


def export(source, options, out):
    return publish(out, "surface.json", *_compute(source, options))


def verify(source, out):
    cfg = load_json(Path(out) / "surface.json")["settings"]
    return replay(out, "surface.json", *_compute(source, cfg))
