"""Conforming all-edge and recursive longest-edge refinement of linear tetrahedra."""

from itertools import combinations

import numpy as np

from .cavity import oriented
from .quality import _OUTWARD, _metrics, analyze
from .schema import keys, number

_EDGES = np.array(list(combinations(range(4), 2)))
# Opposite midpoints in the central octahedron.
_DIAGONALS = ((0, 5), (1, 4), (2, 3))
_CORNERS = ((0, 1, 2), (0, 3, 4), (1, 3, 5), (2, 4, 5))


def settings(raw):
    keys(
        raw,
        (),
        (
            "method",
            "levels",
            "max_edge_m",
            "regions",
            "max_cells",
            "min_mean_ratio",
            "refine_above",
            "max_batches",
        ),
    )
    cfg = dict(
        method="all_edges",
        levels=1,
        regions=[10, 20],
        max_cells=1000000,
        min_mean_ratio=0.0,
        refine_above=1.0,
        max_batches=256,
    )
    cfg.update(raw)
    if "max_edge_m" in cfg:
        cfg["max_edge_m"] = number(cfg["max_edge_m"], "max_edge_m")
    cfg["refine_above"] = number(cfg["refine_above"], "refine_above", positive=False)
    cfg["min_mean_ratio"] = number(cfg["min_mean_ratio"], "min_mean_ratio", positive=False)
    zones = cfg["regions"]
    if (
        cfg["method"] not in ("longest", "all_edges")
        or not isinstance(zones, list)
        or not zones
        or not all(type(k) is int and k in (10, 20) for k in zones)
        or len(set(zones)) != len(zones)
        or any(type(cfg[k]) is not int for k in ("levels", "max_cells", "max_batches"))
        or not 1 <= cfg["levels"] <= 16
        or not 1 <= cfg["max_cells"] <= 5000000
        or not 1 <= cfg["max_batches"] <= 2048
        or not 0 <= cfg["min_mean_ratio"] <= 1
        or cfg["refine_above"] < 0
    ):
        raise ValueError("invalid tetrahedron subdivision controls")
    return cfg


def _split_face(face, mids):
    """Identical triangulation for either orientation and every local numbering."""
    a, b, c = face
    edges = [tuple(sorted(e)) for e in ((a, b), (b, c), (c, a))]
    active = [e for e in edges if e in mids]
    if len(active) == 3:
        i, j, k = [mids[e] for e in edges]
        return [(a, i, k), (i, b, j), (k, j, c), (i, j, k)]
    pieces = [(a, b, c)]
    for u, v in sorted(active):
        result = []
        for f in pieces:
            if u in f and v in f:
                for endpoint in (u, v):
                    result.append(tuple(mids[u, v] if x == endpoint else x for x in f))
            else:
                result.append(f)
        pieces = result
    return pieces


def _red(p, t, ids):
    corner = np.concatenate((t[:, :, None], ids[:, _CORNERS]), axis=2)
    options = []
    scores = []
    for i, (a, b) in enumerate(_DIAGONALS):
        c, d = _DIAGONALS[(i + 1) % 3]
        e, f = _DIAGONALS[(i + 2) % 3]
        local = [[a, b, c, e], [a, b, e, d], [a, b, d, f], [a, b, f, c]]
        choice = oriented(p, ids[:, local].reshape(-1, 4))
        _, q = _metrics(p, choice)
        options.append(choice.reshape(-1, 4, 4))
        scores.append(q.reshape(-1, 4).min(axis=1))
    best = np.argmax(scores, axis=0)
    center = np.stack(options)[best, np.arange(len(t))]
    out = np.concatenate((corner, center), axis=1).reshape(-1, 4)
    return oriented(p, out), np.bincount(best, minlength=3)


def _batch(p, t, edges, index, marked, max_cells):
    """Produce red cells, direct edge bisections and conforming transition fans."""
    counts = marked[index].sum(axis=1)
    full, one, part, keep = (
        np.flatnonzero(m)
        for m in (counts == 6, counts == 1, (counts >= 2) & (counts < 6), counts == 0)
    )
    total = len(keep) + 8 * len(full) + 2 * len(one) + int((4 + 2 * counts[part]).sum())
    if total > max_cells:
        raise ValueError("subdivision exceeds max_cells")
    e = edges[marked]
    ids = np.full(len(edges), -1, dtype=np.int64)
    ids[marked] = np.arange(len(e)) + len(p)
    mid = {tuple(row): i + len(p) for i, row in enumerate(e.tolist())}
    # Parents of added vertices precede their children. Repeated endpoints
    # encode the midpoint rule without separate metadata.
    parents = np.vstack((np.repeat(e, 2, axis=1), t[part]))
    x = np.vstack((p, p[e].mean(axis=1), p[t[part]].mean(axis=1)))
    blocks = [t[keep]]
    origins = [keep]
    diagonals = np.zeros(3, dtype=int)
    if len(full):
        red, diagonals = _red(x, t[full], ids[index[full]])
        blocks.append(red)
        origins.append(np.repeat(full, 8))
    if len(one):
        single = index[one][marked[index[one]]]
        left, right = edges[single].T
        first, second = t[one].copy(), t[one].copy()
        first[first == right[:, None]] = ids[single]
        second[second == left[:, None]] = ids[single]
        blocks.append(np.stack((first, second), axis=1).reshape(-1, 4))
        origins.append(np.repeat(one, 2))
    if len(part):
        fan = []
        for k, row in enumerate(t[part]):
            center = len(p) + len(e) + k
            for face in row[_OUTWARD].tolist():
                for f in _split_face(face, mid):
                    fan.append((center, *f))
        blocks.append(np.array(fan, dtype=np.int64))
        origins.append(np.repeat(part, 4 + 2 * counts[part]))
    c = np.vstack(blocks)
    parent = np.concatenate(origins)
    if len(c) != total or len(parent) != total:
        raise ValueError("transition triangulation count differs")
    info = dict(
        split_edges=len(e),
        all_edges=len(full),
        diagonals=diagonals.tolist(),
        bisections=len(one),
        transition_cells=len(part),
    )
    return x, c, parent, parents, mid, info


def _longest(index, length, wanted):
    """Follow strictly increasing longest-edge paths to terminal complete stars."""
    # Sorted edge IDs break equal length ties on all incident cells.
    order = np.lexsort((np.arange(len(length)), length))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    longest = rank[index].max(axis=1)
    next_edge = np.arange(len(length))
    np.maximum.at(next_edge, rank[index], longest[:, None])
    # An edge maps to a higher-ranked edge of one incident tet or to itself.
    while True:
        step = next_edge[next_edge]
        if np.array_equal(step, next_edge):
            break
        next_edge = step
    selected = np.zeros(len(length), dtype=bool)
    selected[order[next_edge[longest[wanted]]]] = True
    if not np.all(selected[index].sum(axis=1) <= 1):
        raise ValueError("longest-edge propagation selected competing stars")
    return selected


def _trace(a, r, labels, mid):
    out = {}
    for tri, o, n, tag in zip(a.faces.tolist(), a.owners, a.neighbors, labels, strict=True):
        for face in _split_face(tri, mid):
            first = face.index(min(face))
            key = face[first:] + face[:first]
            if key in out:
                raise ValueError("duplicate refined trace")
            out[key] = (int(r[o]), int(r[n]) if n >= 0 else 0, int(tag))
    return out


def _labels(a, r, trace):
    result = []
    for tri, o, n in zip(a.faces.tolist(), a.owners, a.neighbors, strict=True):
        first = tri.index(min(tri))
        row = trace.pop(tuple(tri[first:] + tri[:first]), None)
        if row is None or row[:2] != (r[o], r[n] if n >= 0 else 0):
            raise ValueError("unmatched face, orientation or material after subdivision")
        result.append(row[2])
    if trace:
        raise ValueError("subdivision omitted boundary faces")
    return np.array(result, dtype=np.int64)


def _graph(p, t):
    edges, index = np.unique(
        np.sort(t[:, _EDGES].reshape(-1, 2), axis=1), axis=0, return_inverse=True
    )
    lengths = np.linalg.norm(p[edges[:, 1]] - p[edges[:, 0]], axis=1)
    return edges, index.reshape(-1, 6), lengths


def refine(points, cells, regions, tags, options, *, error=None, selected_cells=None):
    """Return mesh, parent data and diagnostics. Marking thresholds are strict."""
    cfg = settings(options)
    p, t, r, labels = map(np.asarray, (points, cells, regions, tags))
    a = analyze(p, t, r)
    if (
        labels.shape != (len(a.faces),)
        or labels.dtype.kind not in "iu"
        or labels.min() < 1
        or len(t) > cfg["max_cells"]
    ):
        raise ValueError("invalid subdivision labels or cell count")
    p, t, r = p.astype(float), t.astype(np.int64), r.astype(np.int64)
    active = np.isin(r, cfg["regions"])
    if selected_cells is not None:
        if "regions" in options:
            raise ValueError("explicit selection and region controls cannot be combined")
        active = np.asarray(selected_cells)
        if active.shape != (len(t),) or active.dtype.kind != "b":
            raise ValueError("expected a Boolean selection per source tetrahedron")
        active = active.copy()
        cfg["regions"] = np.unique(r[active]).tolist()
    if error is not None:
        err = np.asarray(error)
        if (
            err.shape != (len(t),)
            or err.dtype.kind not in "fiu"
            or not np.isfinite(err).all()
            or err.min() < 0
        ):
            raise ValueError("expected finite nonnegative per-cell error")
        active &= err > cfg["refine_above"]
    roots = np.arange(len(t))
    lineage = []
    stages = []
    old_volumes = a.volumes
    edges, index, length = _graph(p, t)
    for level in range(cfg["levels"]):
        requested = active[roots]
        if "max_edge_m" in cfg:
            requested &= length[index].max(axis=1) > cfg["max_edge_m"]
        if not requested.any():
            break
        while requested.any():
            if len(stages) >= cfg["max_batches"]:
                raise ValueError("recursive propagation exceeded max_batches")
            if cfg["method"] == "all_edges":
                marked = np.zeros(len(edges), bool)
                marked[index[requested]] = True
            else:
                marked = _longest(index, length, requested)
            x, c, parent, verts, mid, stage = _batch(p, t, edges, index, marked, cfg["max_cells"])
            m = r[parent]
            b = analyze(x, c, m, min_mean_ratio=cfg["min_mean_ratio"])
            newtags = _labels(b, m, _trace(a, r, labels, mid))
            volume = np.bincount(parent, weights=b.volumes, minlength=len(t))
            if not np.allclose(volume, a.volumes, rtol=1e-11, atol=0):
                raise ValueError("subdivision changed a parent volume")
            split = np.bincount(parent, minlength=len(t)) > 1
            stage.update(
                level=level + 1,
                requested=int(requested.sum()),
                cells=len(c),
                refined_requested=int((split & requested).sum()),
                min_quality=float(b.mean_ratio.min()),
            )
            stages.append(stage)
            lineage.append(verts)
            requested = (requested & ~split)[parent]
            roots = roots[parent]
            p, t, r, a, labels = x, c, m, b, newtags
            edges, index, length = _graph(p, t)
    if not np.allclose(np.bincount(roots, weights=a.volumes), old_volumes, rtol=2e-11, atol=0):
        raise ValueError("refined volumes differ from the source")
    remaining = None
    if "max_edge_m" in cfg:
        remaining = int(
            np.count_nonzero(active[roots] & (length[index].max(axis=1) > cfg["max_edge_m"]))
        )
    info = dict(
        settings=cfg,
        stages=stages,
        source_cells=len(cells),
        target_cells=len(t),
        flagged_cells=int(active.sum()),
        remaining_above_target=remaining,
        min_quality=float(a.mean_ratio.min()),
        max_edge_m=float(length.max()),
    )
    parents = np.vstack(lineage) if lineage else np.empty((0, 4), dtype=np.int64)
    return (p, t, r, a, labels), dict(cell_parent=roots, node_parents=parents), info
