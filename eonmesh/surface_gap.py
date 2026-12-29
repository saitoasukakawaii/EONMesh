"""Find narrow opposing patches missed by triangle-centroid rays."""

import math

import numpy as np

from .spatial_order import box_pairs
from .triangle_clip import clip_barycentric

_EPS = 256 * np.finfo(float).eps


def _pairs(x, f, normals, ids, reach, cosine, limit, stats):
    """Two inward normal translations meet for every admissible projection."""
    # B-A = distance * normalize(nj-ni) implies A-t*ni = B-t*nj with
    # t = distance / |nj-ni| <= reach / sqrt(2+2*cosine). A common axis
    # separating these boxes at both ends separates them at every such t.
    triangles = x[f[ids]]
    delta = -normals[ids] * (reach / math.sqrt(2 + 2 * cosine))
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    low = np.stack((lo, lo + delta), axis=1)
    high = np.stack((hi, hi + delta), axis=1)
    for batch in box_pairs(low, high, limit, padding=4 * _EPS, batch=2048, context="gap"):
        stats["box_pairs"] += len(batch)
        if stats["box_pairs"] > limit:
            raise ValueError("surface gap candidate pair budget exceeded")
        i, j = ids[batch.T]
        ok = np.einsum("ij,ij->i", normals[i], normals[j]) <= -cosine + _EPS
        ok &= ~np.any(f[i, :, None] == f[j, None, :], axis=(1, 2))
        if ok.any():
            stats["opposing_pairs"] += int(ok.sum())
            yield i[ok], j[ok]


def _projection(a, b, nb, direction):
    """Express A's vertices on B in B's barycentric coordinates along direction."""
    u, v = b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]
    det = np.einsum("ij,ij->i", np.cross(u, v), nb)
    if not np.isfinite(det).all() or np.any(det <= 0):
        raise ValueError("degenerate projected surface triangle")
    dual = np.stack([np.cross(v, nb), np.cross(nb, u)], axis=2) / det[:, None, None]
    offset = a - b[:, :1]
    distance = -np.einsum("ikj,ij->ik", offset, nb) / np.einsum("ij,ij->i", direction, nb)[:, None]
    projection = offset + distance[:, :, None] * direction[:, None, :]
    uv = projection @ dual
    weights = np.concatenate([1 - uv.sum(axis=2, keepdims=True), uv], axis=2)
    weights[np.abs(weights) < _EPS] = 0
    return weights, distance


def _probes(x, f, normals, i, j, reach, stats):
    """Intersect convex projections, then probe the interior and inset corners."""
    d = normals[j] - normals[i]
    d /= np.linalg.norm(d, axis=1)[:, None]
    a, b = x[f[i]], x[f[j]]
    forward, dist = _projection(a, b, normals[j], d)
    # A separating edge of either projected triangle rejects the pair.
    valid = (dist.max(axis=1) > 0) & (dist.min(axis=1) <= reach + _EPS)
    valid &= np.all(forward.max(axis=1) > 0, axis=1)
    k = np.flatnonzero(valid)
    if not len(k):
        return
    reverse, _ = _projection(b[k], a[k], normals[i[k]], -d[k])
    for t in k[np.all(reverse.max(axis=1) > 0, axis=1)]:
        poly = clip_barycentric(forward[t])
        if poly is None:
            continue
        # Signed shoelace sum in the unit reference triangle. Shared
        # points and edges contribute no resolvable footprint.
        u, v = poly[:, 1:3].T
        fraction = u @ np.roll(v, -1) - v @ np.roll(u, -1)
        if fraction <= _EPS:
            continue
        center = poly[:, :3].mean(axis=0)
        interior = np.vstack((center, 0.95 * poly[:, :3] + 0.05 * center))
        distances = interior @ dist[t]
        keep = (distances > _EPS) & (distances <= reach + _EPS)
        if keep.any():
            stats["footprints"] += 1
            yield i[t], j[t], interior[keep] @ a[t], d[t], distances[keep]


def _visible(tree, x, f, probes, stats):
    """Use the complete tagged PLC for visibility, including all end caps."""
    probes = list(probes)
    if not probes:
        return
    origins = np.vstack([p[2] for p in probes])
    counts = np.array([len(p[2]) for p in probes])
    directions = np.repeat([p[3] for p in probes], counts, axis=0)
    stats["rays"] += len(origins)
    hits = tree.intersect_ray(x, f, origins, directions)
    cursor = 0
    for i, j, start, direction, distances in probes:
        shortest = None
        for origin, distance in zip(start, distances):
            ray = hits[cursor]
            cursor += 1
            first = min(((t, k) for k, t, _, _ in ray if k != i and t > 0), default=None)
            if first is None or first[1] != j:
                stats["blocked_or_missed_rays"] += 1
                continue
            if shortest is None or distance < shortest[0]:
                shortest = (float(distance), origin)
        if shortest is not None:
            stats["visible_pairs"] += 1
            distance, origin = shortest
            yield i, j, distance, origin, origin + distance * direction


def samples(tree, x, f, normals, ids, reach, spec, stats):
    stats.update(
        box_pairs=0,
        opposing_pairs=0,
        footprints=0,
        rays=0,
        blocked_or_missed_rays=0,
        visible_pairs=0,
    )
    cosine = spec.get("min_cosine", 0.5)
    limit = spec.get("max_pairs", 2_000_000)
    for i, j in _pairs(x, f, normals, ids, reach, cosine, limit, stats):
        yield from _visible(tree, x, f, _probes(x, f, normals, i, j, reach, stats), stats)


def constrain(tree, x, f, normals, ids, h, spec, lo, scale, report):
    per_gap = spec["samples_per_gap"]
    previous = h.copy()
    reach = min(math.sqrt(3), float(h.max()) / scale * per_gap)
    stats = dict(triangles=len(f), reach=float(reach * scale), shortest_gap=None)
    for i, j, distance, _, _ in samples(tree, x, f, normals, ids, reach, spec, stats):
        gap = float(distance * scale)
        if stats["shortest_gap"] is None or gap < stats["shortest_gap"]:
            stats["shortest_gap"] = gap
        pair = f[[i, j]]
        h[pair] = np.minimum(h[pair], max(lo, gap / per_gap))
    stats["tightened_vertices"] = int(np.count_nonzero(h < previous * (1 - 1e-12)))
    if report is not None:
        report.setdefault("proximity_overlap", []).append(stats)
