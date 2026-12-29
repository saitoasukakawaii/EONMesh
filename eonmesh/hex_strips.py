"""Through-going conforming 1-to-3 refinements along a swept outer ring."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .hex_singular import edge_keys
from .hex_sweep import Topology
from .hex_variational import EDGES


@dataclass
class Strips:
    edges: np.ndarray
    ends: np.ndarray
    groups: np.ndarray
    face_edges: np.ndarray
    count: int

    @property
    def crossings(self):
        return self.groups[self.face_edges[:, :2]]

    def select(self, groups):
        ids = np.asarray(groups)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= self.count
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Invalid strip IDs")
        selected = np.zeros(self.count, bool)
        selected[ids] = True
        touched = selected[self.crossings]
        if np.any(touched.all(1)):
            raise ValueError("Self-intersecting or crossing refinement strips")
        return selected[self.groups], touched


def strips(wall):
    """Group opposite edges into continuous strips, stopping only at ports."""
    q = np.asarray(wall)
    if (
        q.ndim != 2
        or q.shape[1] != 4
        or q.dtype.kind not in "iu"
        or not len(q)
        or q.min() < 0
        or q.max() >= 2**31
        or (np.diff(np.sort(q, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Expected wall Quad4 connectivity")
    keys, rev, counts = np.unique(
        edge_keys(q, np.roll(q, -1, axis=1)), return_inverse=True, return_counts=True
    )
    if counts.max() > 2:
        raise ValueError("Non-manifold wall")
    j = rev.reshape(-1, 4)
    matrix = coo_matrix(
        (np.ones(len(q) * 2, "i1"), (j[:, :2].ravel(), j[:, 2:].ravel())), shape=(len(keys),) * 2
    )
    n, g = connected_components(matrix, directed=False)
    e = np.column_stack([keys >> 32, keys & 0xFFFFFFFF]).astype("i4")
    return Strips(e, counts == 1, g, j, int(n))


def _columns(mesh):
    """Each point on the last swept ring must have one inboard neighbor."""
    wall = mesh.wall
    mask = np.zeros(mesh.local_to_global.max() + 1, bool)
    mask[wall] = True
    count = mask[mesh.cells].sum(1)
    layer = count == 4
    if np.count_nonzero(layer) != len(wall) or np.any((count != 0) & ~layer):
        raise ValueError("Expected one complete outer ring")
    c = mesh.cells[layer]
    inner = np.full(len(mask), -1, "i4")
    for a, b in EDGES:
        i, j = c[:, a], c[:, b]
        cross = mask[i] != mask[j]
        u, v = (
            np.where(mask[i[cross]], i[cross], j[cross]),
            np.where(mask[i[cross]], j[cross], i[cross]),
        )
        if np.any((inner[u] != -1) & (inner[u] != v)):
            raise ValueError("Branched outer ring")
        inner[u] = v
        if np.any(inner[u] != v):
            raise ValueError("Branched outer ring")
    if np.any(inner[mask] < 0) or len(np.unique(inner[mask])) != mask.sum():
        raise ValueError("Missing outer ring column")
    return inner, layer


def refine(mesh, groups, *, coordinates=None, depth_mm=None):
    """Replace one swept annulus layer using noncrossing 1-to-3 strips.

    Each transverse strip section uses four quads spanning a single
    inner edge and three outer ones. The cap tags and zones are inherited.
    New point positions require subsequent smoothing and certification.
    """
    band = strips(mesh.wall)
    flags, faces = band.select(groups)
    inner, layer = _columns(mesh)
    start = len(inner)
    blocks = [mesh.cells[~layer]]
    zones = [mesh.cell_zone[~layer]]
    walls = []
    labels = []
    coord_ids = np.arange(4 * flags.sum(), dtype="i4").reshape(-1, 4) + start
    added = np.full((len(flags), 4), -1, "i4")
    added[flags] = coord_ids

    def chain(i, j, edge):
        ids = added[edge].copy()
        ids[i > j] = ids[i > j][:, [1, 0, 3, 2]]
        p, q, left, r = ids.T
        a, b = inner[i], inner[j]
        strip = np.stack(
            [np.c_[a, b, q, p], np.c_[b, j, r, q], np.c_[p, q, r, left], np.c_[a, p, left, i]],
            axis=1,
        )
        return strip, np.column_stack((i, left, r, j))

    plain = ~faces.any(1)
    q = mesh.wall[plain]
    blocks.append(np.column_stack((inner[q], q)))
    zones.append(mesh.wall_zone[plain])
    walls.append(q)
    labels.append(mesh.wall_zone[plain])
    for j in range(2):
        active = faces[:, j]
        a, b, c, d = np.roll(mesh.wall[active], -j, axis=1).T
        e = band.face_edges[active]
        first, bottom = chain(a, b, e[:, j])
        last, top = chain(d, c, e[:, j + 2])
        blocks.append(np.concatenate([last, first], axis=2).reshape(-1, 8))
        zones.append(np.repeat(mesh.wall_zone[active], 4))
        walls.append(
            np.stack([bottom[:, :-1], bottom[:, 1:], top[:, 1:], top[:, :-1]], axis=2).reshape(
                -1, 4
            )
        )
        labels.append(np.repeat(mesh.wall_zone[active], 3))
    # Every quad hit at an open end has one complete terminal edge.
    edge = band.ends & flags
    terminal = band.edges[edge]
    t = edge_keys(*terminal.T)
    caps = mesh.caps
    nxt = np.roll(caps, -1, axis=1)
    hit = np.isin(edge_keys(caps, nxt), t)
    mask = hit.any(1)
    if mask.sum() != len(t) or hit.sum() != len(t):
        raise ValueError("Ambiguous or missing end face")
    a, b = caps[hit], nxt[hit]
    ix = np.flatnonzero(edge)[np.searchsorted(t, edge_keys(a, b))]
    # The outer edge of the template runs from j to i.
    piece, _ = chain(b, a, ix)
    ids = np.r_[mesh.local_to_global, coord_ids.ravel()]
    topo = Topology(
        np.vstack(blocks),
        np.vstack(walls),
        np.vstack([caps[~mask], piece.reshape(-1, 4)]),
        np.r_[mesh.labels[~mask], np.repeat(mesh.labels[mask], 4)],
        np.concatenate(zones),
        np.concatenate(labels),
        ids,
    )
    if coordinates is None:
        return topo
    v, w = coordinates
    roots = np.unique(mesh.wall)
    if (
        v.shape != (start, 3)
        or w.shape != (len(roots), 3)
        or depth_mm is None
        or not 0.0 < depth_mm < 1000.0
    ):
        raise ValueError("Incorrect vertex coordinates or layer depth")
    a, b = band.edges[flags].T
    outer = np.stack((w[np.searchsorted(roots, a)], w[np.searchsorted(roots, b)]), 1)
    path = np.stack((v[a], v[b]), 1) - outer

    def thirds(q):
        return (2.0 * q + q[:, ::-1]) / 3.0

    W = thirds(outer)
    U = thirds(path)
    U *= depth_mm / np.linalg.norm(U, axis=2, keepdims=True)
    shell = W + U
    base = thirds(v[inner[band.edges[flags]]])
    inside = 0.54 * base + 0.46 * shell
    x = np.vstack([v, np.concatenate([inside, shell], axis=1).reshape(-1, 3)])
    return topo, x, np.vstack([w, W.reshape(-1, 3)])
