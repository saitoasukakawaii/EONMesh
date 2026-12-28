"""Constrained Tet4 fill of oriented multi-material shells, including enclosed voids."""

import numpy as np

from .collision import check_intersections
from .quality import _boundary, analyze
from .schema import keys, number


def settings(raw):
    cfg = dict(
        passes=2, min_triangle_quality=0.35, min_ratio=1.8, max_volume_mm3=None, min_reduction=0.0
    )
    keys(raw, (), cfg)
    cfg.update(raw)
    if (
        type(cfg["passes"]) is not int
        or not 0 <= cfg["passes"] <= 12
        or not 0 <= number(cfg["min_reduction"], "min_reduction", positive=False) < 1
        or not 0 < number(cfg["min_triangle_quality"], "min_triangle_quality") <= 1
        or not 1.1 <= number(cfg["min_ratio"], "min_ratio") <= 10
    ):
        raise ValueError("invalid material simplification controls")
    if cfg["max_volume_mm3"] is not None:
        number(cfg["max_volume_mm3"], "max_volume_mm3")
    return cfg


def _flat_fan(p, tri, node, minimum):
    """Remove one planar interior vertex by choosing a visible neighbor fan."""
    count = len(tri)
    if not 3 <= count <= 24:
        return None
    at = np.argmax(tri == node, axis=1)
    a, b = np.take_along_axis(tri, (at[:, None] + [1, 2]) % 3, axis=1).T
    if len(set(a)) != count or set(a) != set(b):
        return None
    successor = dict(zip(a, b, strict=True))
    k = a[0]
    for j in range(count):
        k = successor[k]
        if k == a[0] and j != count - 1:
            return None
    v, w = p[a] - p[node], p[b] - p[node]
    n = np.cross(v, w).sum(axis=0)
    norm = np.linalg.norm(n)
    if norm == 0:
        return None
    n /= norm
    if np.max(np.abs(v @ n)) > 2e-12 * np.linalg.norm(v, axis=1).max():
        return None
    # Each row chooses a new fan center. Edges incident on that center disappear.
    u, z = p[a][None] - p[a][:, None], p[b][None] - p[a][:, None]
    det = np.cross(u, z) @ n
    q = (2 * np.sqrt(3)) * det / (u * u + z * z + (u - z) ** 2).sum(axis=2)
    ignored = (a[:, None] == a) | (a[:, None] == b)
    q[ignored] = 2
    score = q.min(axis=1)
    best = score.argmax()
    if score[best] < minimum:
        return None
    return a[best]


def decimate(p, faces, pairs, tags, fixed, cfg):
    """Commit independent coplanar disks only, preserving junctions and port vertices."""
    before = len(faces)
    for _ in range(cfg["passes"]):
        order = np.argsort(faces.ravel(), kind="stable")
        count = np.bincount(faces.ravel(), minlength=len(p))
        pos = np.r_[0, np.cumsum(count)]
        identity = np.column_stack((pairs, tags))
        blocked = np.zeros(len(p), bool)
        mapping = np.arange(len(p))
        edits = 0
        for i in np.flatnonzero((count >= 3) & ~fixed):
            if blocked[i]:
                continue
            ids = order[pos[i] : pos[i + 1]] // 3
            if not np.all(identity[ids] == identity[ids[0]]):
                continue
            local = faces[ids]
            if blocked[local].any():
                continue
            survivor = _flat_fan(p, local, i, cfg["min_triangle_quality"])
            if survivor is None:
                continue
            blocked[local] = True
            mapping[i] = survivor
            edits += 1
        if not edits:
            break
        q = mapping[faces]
        keep = np.all(np.diff(np.sort(q, axis=1), axis=1) > 0, axis=1)
        if (~keep).sum() != 2 * edits:
            raise ValueError("unexpected planar decimation count")
        faces, pairs, tags = q[keep], pairs[keep], tags[keep]
    check_intersections(p, faces, context="material faces after simplification")
    return faces, pairs, tags, (before - len(faces)) // 2


def _join(all_faces, constraints):
    """Return the injective map of each constraint into the mesh's face rows."""
    both = np.sort(np.vstack((all_faces, constraints)), axis=1)
    _, inverse = np.unique(both, axis=0, return_inverse=True)
    ids = inverse.ravel()
    n = len(all_faces)
    rows = np.full(ids.max() + 1, -1, dtype=np.int64)
    rows[ids[:n]] = np.arange(n)
    result = rows[ids[n:]]
    if np.any(result < 0) or len(np.unique(result)) != len(constraints):
        raise ValueError("material fill changed a prescribed face")
    return result


def _parity(f):
    i, j, k = f.T
    return (i > j) ^ (j > k) ^ (k > i)


def classify(tets, constraints, pairs):
    """Flood only across unconstrained faces. Classify both sides by winding."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f, left, right = _boundary(tets, np.arange(len(tets)))
    target = _join(f, constraints)
    open_face = np.ones(len(f), bool)
    open_face[target] = False
    if np.any(right[open_face] < 0):
        raise ValueError("unprescribed exterior face in material fill")
    graph = coo_matrix(
        (np.ones(open_face.sum()), (left[open_face], right[open_face])), shape=(len(tets),) * 2
    )
    n, part = connected_components(graph, directed=False)
    swap = _parity(f[target]) != _parity(constraints)
    values = np.where(swap[:, None], pairs[:, ::-1], pairs)
    i, j = left[target], right[target]
    if np.any(values[j < 0, 1] >= 0):
        raise ValueError("missing material at a constrained exterior face")
    rows = np.r_[part[i], part[j[j >= 0]]]
    ids = np.r_[values[:, 0], values[j >= 0, 1]]
    label = np.full(n, -2, dtype=int)
    label[rows] = ids
    if -2 in label or not np.array_equal(label[rows], ids):
        raise ValueError("conflicting orientations in material flood")
    occupied = label[label >= 0]
    if not np.array_equal(np.sort(occupied), np.unique(pairs[pairs >= 0])):
        raise ValueError("a connected material was lost or disconnected")
    return label[part]


def _fill(p, faces, pairs, tags, labels, fixed, options, limit, threshold):
    """Each pair holds connected-component IDs. The exterior is denoted by -1."""
    import tetgen

    cfg = settings(options)
    surf, pairs, tags, removed = decimate(p, faces, pairs, tags, fixed, cfg)
    source, index = np.unique(surf, return_inverse=True)
    tri = index.reshape(-1, 3)
    gen = tetgen.TetGen(p[source], tri.astype(np.int32), np.arange(1, len(tri) + 1, dtype=np.int32))
    volume = cfg["max_volume_mm3"]
    points, cells, _, _ = gen.tetrahedralize(
        order=1,
        nobisect=True,
        nomergefacet=True,
        nomergevertex=True,
        minratio=cfg["min_ratio"],
        fixedvolume=volume is not None,
        maxvolume=volume * 1e-9 if volume is not None else -1.0,
        steinerleft=min(100000, limit),
    )
    if len(cells) > limit or not np.array_equal(points[: len(source)], p[source]):
        raise ValueError("material fill exceeded budget or moved prescribed surface coordinates")
    parts = classify(cells, tri, pairs)
    kept = parts >= 0
    used, conn = np.unique(cells[kept], return_inverse=True)
    if not np.array_equal(used[: len(source)], np.arange(len(source))):
        raise ValueError("an original surface vertex was dropped")
    vertices, t, group = points[used], conn.reshape(-1, 4), parts[kept]
    r = labels[group]
    a = analyze(vertices, t, r, min_mean_ratio=threshold)
    order = _join(tri, a.faces)
    if (
        len(a.faces) != len(tri)
        or not np.array_equal(_parity(tri[order]), _parity(a.faces))
        or not np.array_equal(pairs[order, 0], group[a.owners])
        or not np.array_equal(pairs[order, 1], np.where(a.neighbors < 0, -1, group[a.neighbors]))
    ):
        raise ValueError("material face directions or contacts differ after refill")
    info = dict(
        removed_surface_nodes=removed,
        retained_surface_nodes=len(source),
        faces=len(tri),
        interior_nodes=len(vertices) - len(source),
        tet4=len(t),
        void_cells_removed=int((~kept).sum()),
        settings=cfg,
    )
    return (vertices, t, r, a, tags[order]), group, source, info


def simplify(p, t, a, component, labels, tags, fixed, options, limit, threshold):
    """Back off planar removals when the mesher cannot recover each input triangle."""
    controls = settings(options)
    pairs = np.column_stack(
        (component[a.owners], np.where(a.neighbors < 0, -1, component[a.neighbors]))
    )
    history = []
    for k in range(controls["passes"], -1, -1):
        try:
            result = _fill(
                p, a.faces, pairs, tags, labels, fixed, dict(controls, passes=k), limit, threshold
            )
            mesh, parts, source, info = result
            reduction = 1 - len(parts) / len(t)
            if reduction + 1e-12 < controls["min_reduction"]:
                raise ValueError("insufficient reduction in material tetrahedra")
            before = np.bincount(component, weights=a.volumes)
            after = np.bincount(parts, weights=mesh[3].volumes)
            if not np.allclose(before, after, rtol=2e-9, atol=0):
                raise ValueError("material volume changed after refill")
            info.update(rejected_passes=history, reduction=reduction, source_cells=len(t))
            return result
        except (ValueError, RuntimeError) as exc:
            history.append(dict(passes=k, reason=str(exc)[:240]))
    raise ValueError(f"no feasible constrained material simplification: {history}")
