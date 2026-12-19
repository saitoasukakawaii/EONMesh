"""Surface-only CAD pilot and curvature / opposite-wall sizing.

No volume mesh is constructed here. The pilot samples a sizing function;
the second surface pass still evaluates points on the original OCC geometry.
"""

import numpy as np

from .schema import EXTERIOR, WALL, keys, number
from .surface import normals


def settings(spec, size):
    keys(spec, ("min_size",), ("angle_deg", "gap_factor", "gradation"))
    lo = number(spec["min_size"], "auto_size.min_size")
    angle = number(spec.get("angle_deg", 30.0), "auto_size.angle_deg")
    gap = number(spec.get("gap_factor", 2.0), "auto_size.gap_factor")
    grad = number(spec.get("gradation", 0.4), "auto_size.gradation")
    if lo >= size or angle > 90 or grad > 1:
        raise ValueError("auto_size requires min_size < size, angle_deg <= 90 and gradation <= 1")
    return lo, np.radians(angle), gap, grad


def targets(data, spec, size):
    """Estimate a tangential cap at each pilot vertex, not a prescribed wall height."""
    import igl
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    from .cad_layers import _oriented

    lo, angle, gap, gradation = settings(spec, size)
    p, t, tags, _ = data
    solid = np.isin(tags, [11, 12, WALL, EXTERIOR])
    faces = _oriented(p, t[solid])
    labels = tags[solid]
    h = np.full(len(p), size, dtype=float)
    # Only pair inner and outer material surfaces. Never use a nearby
    # triangle of the same wall to estimate the solid thickness.
    gaps = []
    for side, opposite in ((WALL, EXTERIOR), (EXTERIOR, WALL)):
        nodes = np.unique(faces[labels == side])
        d2 = igl.point_mesh_squared_distance(p[nodes], p, faces[labels == opposite])[0]
        width = np.sqrt(d2)
        if not np.isfinite(width).all() or np.any(width <= 0):
            raise ValueError("invalid gap between CAD interface and outer wall")
        h[nodes] = np.minimum(h[nodes], width * gap)
        gaps.append(width)
    n = normals(p, faces)
    n /= np.linalg.norm(n, axis=1)[:, None]
    centers = p[faces].mean(axis=1)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    ordered = np.sort(edges, axis=1)
    perm = np.lexsort(ordered.T)
    parents = np.tile(np.arange(len(faces)), 3)[perm].reshape(-1, 2)
    a, b = parents.T
    shared = ordered[perm[::2]]
    if not np.array_equal(shared, ordered[perm[1::2]]):
        raise ValueError("expected a closed solid CAD surface")
    turn = np.arccos(np.clip(np.einsum("ij,ij->i", n[a], n[b]), -1.0, 1.0))
    valid = (labels[a] == labels[b]) & (turn > 1.0e-8) & np.isin(labels[a], [WALL, EXTERIOR])
    spacing = angle * np.linalg.norm(centers[a[valid]] - centers[b[valid]], axis=1) / turn[valid]
    np.minimum.at(h, shared[valid].ravel(), np.repeat(spacing, 2))
    np.maximum(h, lo, out=h)
    # A synthetic source with one arc of cost h_i per node gives the
    # shortest-path envelope h_j <= h_i + gradation * distance(i,j).
    u, v = shared.T
    dist = gradation * np.linalg.norm(p[u] - p[v], axis=1)
    N = len(p)
    graph = coo_matrix(
        (np.r_[dist, dist, h], (np.r_[u, v, np.full(N, N)], np.r_[v, u, np.arange(N)])),
        shape=(N + 1, N + 1),
    ).tocsr()
    field = dijkstra(graph, indices=N)[:N]
    if not np.isfinite(field).all():
        raise ValueError("non-finite CAD size field")
    return field, float(min(x.min() for x in gaps))


def sizing_fields(model, data, geom, profiles, report):
    """Use bounded groups of OCC faces, with native sizes also on their edges."""
    p, t, tags, entities = data
    size = geom["size"]
    ids, index = np.unique(entities, return_inverse=True)
    index = index.ravel()
    limits = np.full(len(ids), size, dtype=float)
    fields = []
    field = model.mesh.field
    if "auto_size" in geom:
        h, gap = targets(data, geom["auto_size"], size)
        # Reduce the nodal cap to a per-CAD-face RMS, quantized downward.
        # This keeps thousands of fragmented B-spline faces in a few fields.
        mean = np.sqrt(np.bincount(index, weights=(h[t] ** 2).mean(axis=1)) / np.bincount(index))
        lo = geom["auto_size"]["min_size"]
        bins = np.geomspace(lo, size, 13)
        levels = np.searchsorted(bins, mean * (1 + 1.0e-12), side="right") - 1
        limits = bins[np.clip(levels, 0, len(bins) - 1)]
        for level in np.unique(limits[limits < size]):
            value = field.add("MathEval")
            field.setString(value, "F", str(level))
            fields.append(_restrict(field, value, ids[limits == level]))
        report["auto_size"] = dict(
            pilot_triangles=len(t),
            min_gap=gap,
            min_size=float(h.min()),
            median_size=float(np.median(h)),
            max_size=float(h.max()),
            refined_faces=int((limits < size).sum()),
            cad_faces=len(ids),
        )
    for patch, _ in profiles:
        if "geodesic" not in patch or "size" not in patch:
            continue
        from .geodesic import select

        wall = t[tags == WALL]
        names = entities[tags == WALL]
        allowed = (
            np.isin(names, patch["surfaces"]) if "surfaces" in patch else np.ones(len(names), bool)
        )
        mask = select(p, wall, allowed, patch["geodesic"])
        spec = patch["geodesic"]
        # A geometric support ball bounds tangential sizing on large CAD
        # faces. The actual columns always use intrinsic distance on the final mesh.
        center = spec["center"]
        value = field.add("Ball")
        for key, x in zip(("XCenter", "YCenter", "ZCenter"), center):
            field.setNumber(value, key, x)
        field.setNumber(value, "Radius", spec["radius"])
        field.setNumber(value, "VIn", patch["size"])
        field.setNumber(value, "VOut", 1.0e22)
        fields.append(_restrict(field, value, np.unique(names[mask])))
    return fields, dict(zip(ids.tolist(), limits.tolist()))


def _restrict(field, value, ids):
    key = field.add("Restrict")
    field.setNumber(key, "InField", value)
    field.setNumbers(key, "SurfacesList", ids.tolist())
    field.setNumber(key, "IncludeBoundary", 1)
    return key
