"""Conforming wall edge bisection near concave and convex fluid creases.

Only the original piecewise planar surface is refined. Each split acts on the
entire incident Tet4 star, including the solid side of a coupled interface.
"""

import numpy as np

from .connectivity import TRI_EDGES, incidence
from .quality import analyze
from .schema import FLUID, WALL, keys, number
from .tet_subdivision import _batch, _graph, _labels, _split_face, _trace


def settings(raw):
    keys(
        raw,
        ("method", "angle_deg", "max_edge_m"),
        ("side", "rings", "max_batches", "max_cells", "min_mean_ratio"),
    )
    cfg = dict(side="concave", rings=1, max_batches=32, max_cells=1_000_000, min_mean_ratio=0.0)
    cfg.update(raw)
    for name in ("max_edge_m", "angle_deg", "min_mean_ratio"):
        cfg[name] = number(cfg[name], name, positive=name != "min_mean_ratio")
    if (
        cfg["method"] != "wall_crease"
        or cfg["side"] not in ("concave", "convex", "both")
        or cfg["angle_deg"] >= 180
        or not 0 <= cfg["min_mean_ratio"] <= 1
        or any(type(cfg[k]) is not int for k in ("rings", "max_batches", "max_cells"))
        or not 0 <= cfg["rings"] <= 8
        or not 1 <= cfg["max_batches"] <= 256
        or not 1 <= cfg["max_cells"] <= 5_000_000
    ):
        raise ValueError("invalid wall crease refinement settings")
    return cfg


def _normal(p, wall):
    x, y, z = p[wall.T]
    return np.cross(y - x, z - x)


def _features(p, wall, cfg):
    """Classify the directed dihedral using the fluid-side outward normal."""
    raw, order, _, start, count = incidence(wall, TRI_EDGES)
    if (count > 2).any():
        raise ValueError("non-manifold crease wall")
    at = start[count == 2]
    a, b = order[at], order[at + 1]
    if not np.array_equal(raw[a], raw[b, ::-1]):
        raise ValueError("inconsistent crease wall orientation")
    edge = raw[a]
    n = _normal(p, wall)
    n /= np.linalg.norm(n, axis=1)[:, None]
    u, v = n[a // 3], n[b // 3]
    sharp = np.sum(u * v, axis=1) < np.cos(np.deg2rad(cfg["angle_deg"])) - 1e-12
    sine = np.sum(np.cross(u, v) * (p[edge[:, 1]] - p[edge[:, 0]]), axis=1)
    if cfg["side"] == "concave":
        sharp &= sine < 0
    if cfg["side"] == "convex":
        sharp &= sine > 0
    crease = edge[sharp]
    if not len(crease):
        raise ValueError("no wall crease matches the requested angle and side")
    selected = crease
    for _ in range(cfg["rings"]):
        visited = np.zeros(len(p), dtype=bool)
        visited[selected] = True
        selected = raw[visited[raw].any(axis=1)]
    return np.sort(selected, axis=1), len(crease)


def _targets(p, a, tags, edges, length, cfg):
    selected, count = _features(p, a.faces[tags == WALL], cfg)
    # Protect every edge on a non-wall patch, including the port rims.
    fixed = a.faces[tags != WALL][:, TRI_EDGES].reshape(-1, 2)
    # A pair of node IDs is unique for a mesh with this point count.
    code = edges[:, 0].astype(np.int64) * len(p) + edges[:, 1]

    def locate(pairs):
        keys = pairs[:, 0].astype(np.int64) * len(p) + pairs[:, 1]
        ids = np.searchsorted(code, keys)
        if np.any(ids >= len(edges)) or not np.array_equal(code[ids], keys):
            raise ValueError("wall edge missing from volume mesh")
        return ids

    mask = np.zeros(len(edges), dtype=bool)
    mask[locate(selected)] = True
    protected = locate(np.sort(fixed, axis=1))
    total = int(mask.sum())
    mask[protected] = False
    eligible = int(mask.sum())
    if not eligible:
        raise ValueError("all target edges belong to protected patches")
    marked = mask & (length > cfg["max_edge_m"] * (1 + 1e-12))
    return marked, dict(
        crease_edges=count,
        selected_edges=eligible,
        protected_edges=total - eligible,
        above_target=int(marked.sum()),
        selected_max_m=float(length[mask].max()),
    )


def _disjoint(index, length, candidates):
    """Greedily pack full stars longest first, with global IDs breaking ties."""
    cell, slot = np.nonzero(candidates[index])
    edges = index[cell, slot]
    order = np.argsort(edges, kind="stable")
    ids, starts = np.unique(edges[order], return_index=True)
    # Only candidate stars enter the sparse conflict graph.
    cell = cell[order]
    ends = np.r_[starts[1:], len(cell)]
    used = np.zeros(len(index), dtype=bool)
    chosen = np.zeros(len(candidates), dtype=bool)
    for j in np.argsort(-length[ids], kind="stable"):
        star = cell[starts[j] : ends[j]]
        if not used[star].any():
            chosen[ids[j]] = True
            used[star] = True
    if not chosen.any() or np.any(chosen[index].sum(axis=1) > 1):
        raise ValueError("invalid packing of crease edge stars")
    return chosen, used


def _face_parents(before, after, roots, mid):
    parent = {}
    for face, i in zip(before.tolist(), roots, strict=True):
        for child in _split_face(face, mid):
            parent[tuple(sorted(child))] = i
    try:
        result = [parent.pop(tuple(row)) for row in np.sort(after, axis=1).tolist()]
    except KeyError as exc:
        raise ValueError("unexpected child wall triangle") from exc
    if parent:
        raise ValueError("crease subdivision dropped a wall triangle")
    return np.asarray(result, dtype=np.int64)


def refine(p, t, r, a, tags, options):
    """Supported through subdivide-tet on a verified source with no hanging nodes."""
    cfg = settings(options)
    p, t, r, tags = map(np.asarray, (p, t, r, tags))
    floor = cfg["min_mean_ratio"]
    if len(t) > cfg["max_cells"] or a.mean_ratio.min() < floor:
        raise ValueError("source violates wall refinement cell or quality limits")
    src = np.flatnonzero(tags == WALL)
    if not len(src) or np.any(r[a.owners[src]] != FLUID):
        raise ValueError("wall crease refinement needs a fluid-side wall")
    initial = _normal(p, a.faces[src])
    original = a.volumes
    old_points = len(p)
    roots = np.arange(len(t))
    ancestry = np.arange(len(src))
    stages, lineage = [], []
    flagged = np.zeros(len(t), dtype=bool)
    while True:
        edges, index, length = _graph(p, t)
        target, stats = _targets(p, a, tags, edges, length, cfg)
        if not target.any():
            break
        if len(stages) >= cfg["max_batches"]:
            raise ValueError("wall crease target not reached within max_batches")
        marked, used = _disjoint(index, length, target)
        flagged[roots[used]] = True
        x, c, parent, verts, mid, row = _batch(p, t, edges, index, marked, cfg["max_cells"])
        m = r[parent]
        b = analyze(x, c, m, min_mean_ratio=floor)
        labels = _labels(b, m, _trace(a, r, tags, mid))
        ancestry = _face_parents(a.faces[tags == WALL], b.faces[labels == WALL], ancestry, mid)
        if row["transition_cells"] or row["all_edges"] or len(verts) != len(mid):
            raise ValueError("competing edges in a wall refinement batch")
        roots = roots[parent]
        lineage.append(verts)
        stages.append(dict(**row, **stats, cells=len(c), min_quality=float(b.mean_ratio.min())))
        p, t, r, a, tags = x, c, m, b, labels
    if not np.allclose(np.bincount(roots, weights=a.volumes), original, rtol=2e-11, atol=0):
        raise ValueError("wall subdivision changed a parent volume")
    ids = np.flatnonzero(tags == WALL)
    final = _normal(p, a.faces[ids])
    area = np.linalg.norm(initial, axis=1)
    sums = np.zeros_like(initial)
    np.add.at(sums, ancestry, final)
    error = np.linalg.norm(sums - initial, axis=1) / area
    if np.max(error) > 2e-11 or np.any(np.sum(final * initial[ancestry], axis=1) <= 0):
        raise ValueError("wall subdivision changed a parent oriented area")
    parents = np.vstack(lineage) if lineage else np.empty((0, 4), dtype=np.int64)
    history = dict(
        cell_parent=roots, node_parents=parents, wall_boundary_ids=ids, wall_parent=src[ancestry]
    )
    info = dict(
        settings=cfg,
        stages=stages,
        source_cells=len(original),
        target_cells=len(t),
        flagged_cells=int(flagged.sum()),
        remaining_above_target=stats["above_target"],
        min_quality=float(a.mean_ratio.min()),
        max_edge_m=float(length.max()),
        wall=dict(
            **stats,
            source_triangles=len(src),
            target_triangles=len(ids),
            added_nodes=len(p) - old_points,
            max_oriented_area_error=float(error.max()),
        ),
    )
    return (p, t, r, a, tags), history, info
