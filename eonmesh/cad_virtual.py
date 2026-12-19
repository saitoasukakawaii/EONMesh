"""Release artificial CAD seams by retriangulating disjoint, nearly planar stars.

The CAD solids and the coordinates of retained vertices never change. Each
replacement keeps a conservative list of source faces, including both sides
of any released seam. Perform this before inserting *any* volume nodes.
"""

import numpy as np

from .schema import EXTERIOR, WALL, keys, number
from .surface import normals


def settings(spec):
    keys(spec, ("deviation",), ("angle_deg", "edge_factor", "min_shape", "protect"))
    deviation = number(spec["deviation"], "virtual_topology.deviation")
    angle = number(spec.get("angle_deg", 15.0), "virtual_topology.angle_deg")
    factor = number(spec.get("edge_factor", 1.2), "virtual_topology.edge_factor")
    shape = number(spec.get("min_shape", 0.50), "virtual_topology.min_shape")
    protect = spec.get("protect", [])
    if angle > 60 or factor > 2 or shape > 1:
        raise ValueError("invalid virtual topology shape, angle or edge limit")
    if (
        not isinstance(protect, list)
        or any(type(i) is not int or i <= 0 for i in protect)
        or len(set(protect)) != len(protect)
    ):
        raise ValueError("virtual_topology.protect needs distinct positive CAD IDs")
    return deviation, np.cos(np.radians(angle)), factor, shape, protect


def _candidates(p, t, labels, ids, local, locked, sizes, spec):
    """Test all fan diagonals of each manifold one-ring, grouped by valence."""
    deviation, cosine, factor, minimum, _ = settings(spec)
    vertex = t.ravel()
    order = np.argsort(vertex, kind="stable")
    incident = order // 3
    first = np.roll(t, -1, axis=1).ravel()[order]
    second = np.roll(t, 1, axis=1).ravel()[order]
    degree = np.bincount(vertex, minlength=len(p))
    offset = np.cumsum(degree) - degree
    normal = normals(p, t)
    for valence in range(4, 13):
        center = np.flatnonzero((degree == valence) & ~locked)
        cols = np.arange(valence)
        row = offset[center, None] + cols
        star = incident[row]
        seam = np.ptp(ids[star], axis=1) > 0
        center, row, star = center[seam], row[seam], star[seam]
        if not len(star):
            continue
        # Sort the opposite directed edges into a closed simple polygon.
        link = first[row]
        nxt = second[row]
        follows = nxt[:, :, None] == link[:, None, :]
        if not np.all(follows.sum(axis=2) == 1):
            raise ValueError("nonmanifold virtual topology star")
        successor = follows.argmax(axis=2)
        ring = np.zeros_like(star)
        rows = np.arange(len(star))
        for j in range(1, valence):
            ring[:, j] = successor[rows, ring[:, j - 1]]
        if np.any(np.diff(np.sort(ring, axis=1), axis=1) == 0):
            raise ValueError("disconnected virtual topology star")
        ring_nodes = np.take_along_axis(link, ring, axis=1)
        star = np.take_along_axis(star, ring, axis=1)
        n = normal[star]
        unit = n / np.linalg.norm(n, axis=2, keepdims=True)
        axis = n.sum(axis=1)
        norm = np.linalg.norm(axis, axis=1)
        axis /= np.maximum(norm, 1.0e-100)[:, None]
        # Both old and new surfaces are graphs over the same polygon.
        # Their common slab bounds their displacement along the projection axis.
        height = np.einsum("ijk,ik->ij", p[ring_nodes] - p[center, None], axis)
        width = np.maximum(0, height.max(1)) - np.minimum(0, height.min(1))
        aligned = np.einsum("ijk,ik->ij", unit, axis).min(1)
        turns = np.einsum("ijk,ijk->ij", unit, np.roll(unit, 1, axis=1)).min(1)
        keep = (width <= deviation) & (turns >= cosine) & (aligned >= cosine)
        if not keep.any():
            continue
        center, star, ring_nodes, axis, width = (
            x[keep] for x in (center, star, ring_nodes, axis, width)
        )
        # Triangulate from each possible pivot. Positive projected areas exclude
        # folds and external diagonals. Prefer the best worst triangle shape.
        limit = factor * np.minimum(sizes[center], sizes[ring_nodes].min(1))
        score = np.zeros(len(center))
        pivot = np.zeros(len(center), int)
        for j in cols:
            polygon = p[np.roll(ring_nodes, -j, axis=1)]
            u = polygon[:, 1:-1] - polygon[:, :1]
            v = polygon[:, 2:] - polygon[:, :1]
            cross = np.cross(u, v)
            area = np.linalg.norm(cross, axis=2)
            side = np.einsum("ijk,ik->ij", cross, axis)
            edges = np.stack([(u * u).sum(2), (v * v).sum(2), ((u - v) ** 2).sum(2)])
            quality = 2 * np.sqrt(3) * area / edges.sum(0)
            feasible = ((side > cosine * area) & (quality >= minimum)).all(1)
            feasible &= edges[0, :, 1:].max(1) <= limit**2
            best = quality.min(1)
            improve = feasible & (best > score)
            pivot[improve] = j
            score[improve] = best[improve]
        for i in np.flatnonzero(score):
            poly = np.roll(ring_nodes[i], -pivot[i])
            parent = np.roll(star[i], -pivot[i])
            yield (-score[i], width[i], int(center[i]), poly, local[parent], int(labels[parent[0]]))


def merge(data, geom, sizes):
    from .cad_layers import _oriented
    from .cad_patches import plan, profiles

    p, t, tags, entities = data
    spec = geom["virtual_topology"]
    protect = settings(spec)[-1]
    if not set(protect) <= set(entities):
        raise ValueError("unknown protected CAD face ID")
    sel = np.flatnonzero(np.isin(tags, [WALL, EXTERIOR, 11, 12]))
    faces = _oriented(p, t[sel])
    labels = tags[sel]
    locked = np.zeros(len(p), bool)
    locked[t[~np.isin(tags, [WALL, EXTERIOR])]] = True
    locked[t[np.isin(entities, protect)]] = True
    # Keep original patch edges, every prescribed local patch, and its one-ring.
    specs = profiles(geom) if "boundary_layer" in geom else []
    if any("ball" in patch or "geodesic" in patch or "surfaces" in patch for patch, _ in specs):
        wall = t[tags == WALL]
        nodes, inv = np.unique(wall, return_inverse=True)
        layout = plan(p[nodes], inv.reshape(-1, 3), entities[tags == WALL], specs)
        requested = len(geom["boundary_layer"].get("patches", [{}]))
        zone = (layout.zone > 0) & (layout.zone <= requested)
        locked[wall[zone[inv.reshape(-1, 3)].any(1)]] = True
        for patch, _ in specs:
            if "surfaces" in patch:
                locked[t[np.isin(entities, patch["surfaces"])]] = True
    for ball in geom.get("refinement_balls", []):
        locked[np.linalg.norm(p - ball["center"], axis=1) <= ball["radius"]] = True
    occupied = set()
    for i, j, k in faces.tolist():
        for a, b in ((i, j), (j, k), (k, i)):
            occupied.add((min(a, b), max(a, b)))
    choices = list(_candidates(p, faces, labels, entities[sel], sel, locked, sizes, spec))
    keep = np.ones(len(t), bool)
    new = []
    changed = []
    origins = []
    owner = []
    for _, width, vertex, ring, star, tag in sorted(choices, key=lambda x: x[:3]):
        if not keep[star].all():
            continue
        diagonals = [(min(int(ring[0]), int(v)), max(int(ring[0]), int(v))) for v in ring[2:-1]]
        if any(edge in occupied for edge in diagonals):
            continue
        occupied.update(diagonals)
        keep[star] = False
        fan = np.column_stack([np.full(len(ring) - 2, ring[0]), ring[1:-1], ring[2:]])
        new.append(fan)
        changed.extend([tag] * len(fan))
        # The representative is the source face along the retained opposite edge.
        owner.extend(entities[star[1:-1]])
        origins.append((tag, ring, sorted(set(entities[star].tolist())), float(width)))
    result = (
        p,
        np.vstack([t[keep], *new]),
        np.r_[tags[keep], np.asarray(changed, dtype=tags.dtype)],
        np.r_[entities[keep], np.asarray(owner, dtype=entities.dtype)],
    )
    return result, origins
