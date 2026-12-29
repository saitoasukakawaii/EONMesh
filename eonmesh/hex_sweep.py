"""Assemble variable-size O-grid sweeps without intermediate simplices.

A tube's rows are numbered in axial order, then its transition vertices.
Interfaces use combinatorial face matching. No coordinate tolerance can
accidentally join the two sides of a narrow dissection flap.
"""

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .hex_sections import Section, connect


@dataclass(frozen=True)
class Sweep:
    """A sequence of sections with optional explicit transition locations.

    locations[k] defines insertion sites for rows k and k+1, measured on
    the coarser of the two rows. Unspecified transitions use connect's
    default. Extra points are numbered in axial order after all rows.
    """

    rows: tuple[Section, ...]
    locations: dict[int, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self):
        if (
            len(self.rows) < 2
            or not all(isinstance(x, Section) for x in self.rows)
            or any(
                type(k) is not int
                or not 0 <= k < len(self.rows) - 1
                or self.rows[k] == self.rows[k + 1]
                for k in self.locations
            )
        ):
            raise ValueError("Invalid sweep or misplaced transition")

    def topology(self):
        """Return row offsets, Hex8, wall quads, and interpolation pairs."""
        sizes = np.array([a.size for a in self.rows], dtype=np.int64)
        off = np.r_[0, sizes.cumsum()]
        total = int(off[-1])
        if total >= 2**31:
            raise ValueError("Sweep exceeds 32-bit point indexing")
        cells, wall, pairs = [], [], []
        for i, (a, b) in enumerate(pairwise(self.rows)):
            c, f, p = connect(a, b, self.locations.get(i))
            if total + len(p) >= 2**31:
                raise ValueError("Transition exceeds 32-bit point indexing")
            for arr in (c, f):
                arr += int(off[i])
                if len(p):
                    new = arr >= int(off[i + 2])
                    arr[new] += total - int(off[i + 2])
            cells.append(c)
            wall.append(f)
            if len(p):
                pairs.append(p + int(off[i]))
                total += len(p)
        return (
            off[:-1].astype("i4"),
            np.vstack(cells),
            np.vstack(wall),
            np.vstack(pairs) if pairs else np.empty((0, 2), "i4"),
        )


@dataclass(frozen=True)
class End:
    """One tube end in a cyclic Y seam. Side 0 starts the tube, 1 ends it."""

    tube: str
    side: int
    column: int
    turns: int = 0

    def __post_init__(self):
        if (
            type(self.side) is not int
            or self.side not in (0, 1)
            or type(self.column) is not int
            or type(self.turns) is not int
        ):
            raise ValueError("Invalid Y junction end")


@dataclass(frozen=True)
class Topology:
    cells: np.ndarray
    wall: np.ndarray
    caps: np.ndarray
    labels: np.ndarray
    cell_zone: np.ndarray
    wall_zone: np.ndarray
    local_to_global: np.ndarray

    def stack(self, core_mm, surface_mm, design, *, strict=True):
        """Reconstruct Hex8s from the optimized core and wall coordinates.

        Wall positions use increasing global index of their core endpoint.
        The layer parameter follows the Euclidean edge of each column.
        """
        from . import hex_layers as layers
        from .centerline_hex import norm

        core = np.asarray(core_mm, dtype=float)
        wall = np.asarray(surface_mm, dtype=float)
        roots = np.unique(self.wall)
        if (
            core.shape != (int(self.local_to_global.max()) + 1, 3)
            or wall.shape != (len(roots), 3)
            or not np.isfinite(core).all()
            or not np.isfinite(wall).all()
        ):
            raise ValueError("Incorrect core or wall coordinates for this sweep")
        h = norm(core[roots] - wall)
        if strict and np.any(abs(h - design.depth_mm) > 1.0e-7):
            raise ValueError("Stack depth differs from the prescribed total height")
        args = layers.stack(
            core, self.cells, self.wall, wall, self.caps, self.labels, design.heights(h)
        )
        return args, np.concatenate([self.cell_zone, np.tile(self.wall_zone, design.layers)])


def _merge(count, pair_list):
    if not pair_list:
        return np.arange(count, dtype="i4")
    pairs = np.vstack(pair_list)
    ids, inv = np.unique(pairs.ravel(), return_inverse=True)
    a, b = inv.reshape(-1, 2).T
    adj = coo_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(len(ids), len(ids)))
    n, labels = connected_components(adj, directed=False)
    first = np.full(n, len(ids), "i4")
    np.minimum.at(first, labels, np.arange(len(ids)))
    parent = np.arange(count, dtype="i4")
    parent[ids] = ids[first[labels]]
    keep = parent == np.arange(count)
    return np.cumsum(keep, dtype="i4")[parent] - 1


def assemble(tubes: dict[str, Sweep], junctions, openings: dict[tuple[str, int], int]):
    """Generate core and wall connectivity for a network of tubes.

    Each junction is a cyclic triple of End objects. The left patch at
    each end shares every node with the next end's right patch. Each end
    must occur either in a junction or in the openings mapping. Zone IDs
    are 1-based, in insertion order of tubes. Check physical orientation
    and the complete boundary using native_check after placing points.
    """
    if (
        not tubes
        or len(tubes) > 65535
        or not openings
        or not all(isinstance(tag, int) and 0 < tag < 2**31 for tag in openings.values())
    ):
        raise ValueError("Invalid sweep network or boundary tags")
    ends = {}
    cells, wall, caps, tags, groups, patches = [], [], [], [], [], []
    total = 0
    for i, (name, tube) in enumerate(tubes.items(), 1):
        off, c, w, p = tube.topology()
        size = int(off[-1]) + tube.rows[-1].size + len(p)
        if total + size >= 2**31:
            raise ValueError("Network exceeds 32-bit point indexing")
        cells.append(c + total)
        wall.append(w + total)
        groups.append(np.full(len(c), i, "u2"))
        patches.append(np.full(len(w), i, "u2"))
        for side in (0, 1):
            key = name, side
            base = total + int(off[-side])
            d = tube.rows[-side]
            if key in openings:
                q = d.quads if side else d.quads[:, ::-1]
                caps.append(base + q)
                tags.append(np.full(len(q), openings[key], "i4"))
            else:
                ends[key] = (d, base)
        total += size
    if len(caps) != len(openings):
        raise ValueError("Opening references an unknown endpoint")
    pairs = []
    for junction in junctions:
        if len(junction) != 3:
            raise ValueError("Each Y junction must have three ends")
        parts = []
        for a in junction:
            key = a.tube, a.side
            if key not in ends:
                raise ValueError("Unknown, repeated or capped junction endpoint")
            d, base = ends.pop(key)
            left, right, chord = d.partition(a.column, a.turns, not a.side)
            parts.append((left + base, right + base, len(chord), d.layers))
        for i, (left, _, height, rings) in enumerate(parts):
            _, right, h, layers = parts[(i + 1) % 3]
            if len(left) != len(right) or height != h or layers != rings:
                raise ValueError("Incompatible Y junction patches")
            pairs.append(np.column_stack([left, right]))
    if ends:
        raise ValueError("Unpaired sweep endpoints")
    merge = _merge(total, pairs)
    return Topology(
        merge[np.vstack(cells)],
        merge[np.vstack(wall)],
        merge[np.vstack(caps)],
        np.concatenate(tags),
        np.concatenate(groups),
        np.concatenate(patches),
        merge,
    )
