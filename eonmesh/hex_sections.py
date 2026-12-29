"""Conforming quadrilateral sections, three-way seams and Hex8 transitions.

Indices advance counter-clockwise around a tube viewed from downstream.
A rectangular central patch is surrounded by concentric O-grid rings. Each
transition inserts two subdivisions along one direction of that rectangle.
The split crosses the central patch and both O-grid sides. All adjacent
sections use exactly the same quadrilateral faces at their common end.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class Section:
    width: int
    height: int
    layers: int

    def __post_init__(self):
        if not all(type(i) is int and i > 0 for i in (self.width, self.height, self.layers)):
            raise ValueError("Section dimensions must be positive integers")

    @property
    def n(self):
        return 2 * (self.width + self.height)

    @property
    def size(self):
        return (self.width + 1) * (self.height + 1) + self.n * self.layers

    @cached_property
    def hub(self):
        return np.arange((self.width + 1) * (self.height + 1), dtype="i4").reshape(
            self.height + 1, self.width + 1
        )

    @cached_property
    def rings(self):
        b = self.hub
        rim = np.r_[b[0, :-1], b[:-1, -1], b[-1, :0:-1], b[:0:-1, 0]]
        annulus = b.size + np.arange(self.layers * self.n, dtype="i4").reshape(-1, self.n)
        return np.vstack([rim, annulus])

    @property
    def boundary(self):
        return self.rings[-1]

    @cached_property
    def quads(self):
        w = self.width
        a = self.hub[:-1, :-1].ravel()
        mid = a[:, None] + np.array([0, 1, w + 2, w + 1], "i4")
        r = self.rings
        pad = np.stack(
            [r[1:], np.roll(r[1:], -1, axis=1), np.roll(r[:-1], -1, axis=1), r[:-1]], axis=2
        )
        return np.vstack([mid, pad.reshape(-1, 4)])

    @cached_property
    def laplacian(self):
        q = self.quads
        a, b = q.ravel(), q[:, [1, 2, 3, 0]].ravel()
        g = coo_matrix((np.ones(len(a)), (a, b)), shape=(self.size,) * 2).tocsr()
        g = g + g.T
        return diags(g.sum(1).A.ravel()) - g

    def oriented(self, turns=0, reflected=False):
        """View a hub after a quarter rotation and optional reflection."""
        z = np.rot90(self.hub, turns)
        if reflected:
            z = z.T
        start = int(np.flatnonzero(self.rings[0] == z[0, 0])[0])
        p = (start + (-1 if reflected else 1) * np.arange(self.n)) % self.n
        return z, self.rings[:, p]

    def partition(self, column, turns=0, reflected=False):
        """Left/right patch and common chord IDs for a Y junction."""
        z, r = self.oriented(turns, reflected)
        h, w = np.array(z.shape) - 1
        if not 0 < column < w:
            raise ValueError("Seam must lie inside the central rectangle")
        a = 2 * column + h
        left = np.r_[z[:, column::-1].ravel(), r[1:, (column - np.arange(a + 1)) % self.n].ravel()]
        right = np.r_[
            z[:, column:].ravel(), r[1:, (column + np.arange(self.n - a + 1)) % self.n].ravel()
        ]
        chord = np.r_[r[:0:-1, column], z[:, column], r[1:, self.n + column - a]]
        return left, right, chord

    def interpolate(self, rim, chord=None):
        """Harmonic fill of one or multiple rings, with optional seam."""
        p = np.asarray(rim, float)
        if p.shape[-2:] != (self.n, 3) or not np.isfinite(p).all():
            raise ValueError("Invalid rim")
        v = np.zeros((self.size, p.size // (self.n * 3), 3))
        v[self.boundary] = p.reshape(-1, self.n, 3).transpose(1, 0, 2)
        free = np.ones(self.size, bool)
        free[self.boundary] = False
        if chord is not None:
            chord = np.asarray(chord)
            if (
                chord.ndim != 1
                or len(chord) < 3
                or chord.dtype.kind not in "iu"
                or chord.min() < 0
                or chord.max() >= self.size
                or free[chord[[0, -1]]].any()
                or not free[chord[1:-1]].all()
                or len(np.unique(chord)) != len(chord)
            ):
                raise ValueError("Invalid chord")
            v[chord] = np.linspace(v[chord[0]], v[chord[-1]], len(chord))
            free[chord] = False
        mat = self.laplacian[free]
        rhs = -(mat @ v.reshape(self.size, -1))
        v[free] = splu(mat[:, free].tocsc()).solve(rhs).reshape(-1, v.shape[1], 3)
        return v.transpose(1, 0, 2).reshape(*p.shape[:-2], self.size, 3)


def _bands(section, axis):
    """Index a complete transverse sweep and the two unaffected ring sectors."""
    b, r = section.oriented(axis)
    w, h = b.shape[1] - 1, b.shape[0] - 1
    i = np.arange(w + 1)
    lines = np.vstack([r[:0:-1, i], b, r[1:, (2 * w + h - i) % section.n]]).T
    side = np.r_[w + np.arange(h), 2 * w + h + np.arange(h)]
    nxt = (side + 1) % section.n
    pads = np.stack([r[1:, side], r[1:, nxt], r[:-1, nxt], r[:-1, side]], 2)
    return lines, pads.reshape(-1, 4), np.c_[r[-1, side], r[-1, nxt]]


def _loft(a, b):
    return np.column_stack((a, b))


def _sides(a, b):
    return np.column_stack((a, b[:, ::-1]))


def connect(start, end, locations=None):
    """Return cells, outer quads and pairs defining extra midpoint lines.

    Point order is the start section, the end section, then the extra points.
    Each pair gives two section nodes whose average initializes an extra node.
    For a variable section, specify disjoint two-interval spans by their first
    index on the coarser side. Only one axis may change per axial interval.
    The topology is exact. The coordinates need smoothing and a positive
    determinant check before use.
    """
    delta = np.array([end.width - start.width, end.height - start.height])
    if start.layers != end.layers or np.count_nonzero(delta) > 1 or np.any(delta % 2):
        raise ValueError("Change only one hub axis by an even number")
    if np.all(delta == 0):
        edge = np.column_stack((start.boundary, np.roll(start.boundary, -1)))
        return (
            _loft(start.quads, start.size + start.quads),
            _sides(edge, edge + start.size),
            np.empty((0, 2), "i4"),
        )
    axis = int(delta[1] != 0)
    flip = bool(delta[axis] < 0)
    coarse, fine = (end, start) if flip else (start, end)
    a, pa, sa = _bands(coarse, axis)
    b, pb, sb = _bands(fine, axis)
    for r in (a, pa, sa) if flip else (b, pb, sb):
        r += start.size
    n = abs(delta[axis]) // 2
    w = len(a) - 1
    if locations is None:
        locations = np.rint((np.arange(n) + 0.5) * w / n - 1).astype(int)
    spans = np.asarray(locations)
    if (
        spans.shape != (n,)
        or spans.dtype.kind not in "iu"
        or spans.min() < 0
        or spans.max() > w - 2
        or (np.diff(spans) < 2).any()
    ):
        raise ValueError("Transition spans must be ordered and disjoint")
    patch = []
    pairs = []
    i, j = 0, 0
    for k in range(n):
        while i < spans[k]:
            patch.append([a[i], a[i + 1], b[j + 1], b[j]])
            i, j = i + 1, j + 1
        # Two coarse intervals ABC meet four refined intervals HG F ED.
        # Consecutive intervals share an interior line middle through the section.
        A, B, C = a[i : i + 3]
        H, G, F, E, D = b[j : j + 5]
        middle = np.arange(len(B), dtype="i4") + start.size + end.size + k * len(B)
        pairs.append(np.c_[B, F])
        patch.extend([[A, B, middle, H], [B, C, D, middle], [middle, D, E, F], [H, middle, F, G]])
        i, j = i + 2, j + 4
    while i < w:
        patch.append([a[i], a[i + 1], b[j + 1], b[j]])
        i, j = i + 1, j + 1
    p = np.asarray(patch)
    a, b, c, d = p.transpose(1, 0, 2)
    cells = np.stack(
        [a[:, :-1], b[:, :-1], b[:, 1:], a[:, 1:], d[:, :-1], c[:, :-1], c[:, 1:], d[:, 1:]], axis=2
    )
    skin = np.vstack([p[:, :, 0], p[:, ::-1, -1], _sides(sa, sb)])
    cells = np.vstack([cells.reshape(-1, 8), _loft(pa, pb)])
    if flip:
        cells = cells[:, [4, 5, 6, 7, 0, 1, 2, 3]]
        skin = skin[:, ::-1]
    return cells, skin, np.vstack(pairs)
