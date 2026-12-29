"""Optional physical size windows and geometric constraints, in mm.

Fit expects one collapsed cell per wall quad. Its bottom is the core
interface and its top is the lumen wall. Projected first height assumes
straight columns with the specified first edge length.
"""

from dataclasses import dataclass

import numpy as np

from . import centerline_hex as hx
from .hex_layers import columns
from .hex_singular import edge_keys
from .hex_variational import EDGES


@dataclass(frozen=True)
class Window:
    core_mm: tuple[float, float] = (0.8, 1.0)
    tangent_mm: tuple[float, float] = (0.5, 0.8)
    first_mm: tuple[float, float] = (0.15, 0.2)
    layers: tuple[int, int] = (3, 4)
    growth: tuple[float, float] = (1.2, 1.3)

    def __post_init__(self):
        for pair in vars(self).values():
            if len(pair) != 2 or not np.isfinite(pair).all() or not 0.0 < pair[0] <= pair[1]:
                raise ValueError("Invalid FSI size window")
        if any(type(x) is not int for x in self.layers) or self.growth[0] < 1.0:
            raise ValueError("Invalid layer count or growth interval")

    def guard_flags(self, points, cells, levels, volumes, *, include_wall=False):
        """Physical failure bits on fixed-connectivity stars, independently of C++.

        Bits 0..11 represent individual core edges, 12 mean edge length,
        13 volume-equivalent length, and 14 first normal. For sliding
        walls, bits 15 through 18 protect each outer quad edge.
        """

        def outside(x, band):
            return (x < band[0] - 1.0e-11) | (x > band[1] + 1.0e-11)

        sel = levels == 0
        c = cells[sel]
        out = np.zeros(len(levels), dtype=np.uint32 if include_wall else np.uint16)
        core = np.zeros(len(c), dtype=np.uint16)
        avg = np.zeros(len(c))
        for bit, (i, j) in enumerate(EDGES):
            d = hx.norm(points[c[:, i]] - points[c[:, j]])
            avg += d / 12.0
            core[outside(d, self.core_mm)] |= 1 << bit
        core[outside(avg, self.core_mm)] |= 1 << 12
        core[outside(np.cbrt(volumes[sel]), self.core_mm)] |= 1 << 13
        out[sel] = core
        ix = np.flatnonzero(levels == 1)
        if len(ix):
            layer = points[cells[ix]]
            normal = hx.unit(np.cross(layer[:, 6] - layer[:, 4], layer[:, 7] - layer[:, 5]))
            h = np.einsum("ij,ij->i", normal, (layer[:, 4:] - layer[:, :4]).mean(1))
            out[ix[outside(h, self.first_mm)]] |= 1 << 14
            if include_wall:
                edges = hx.norm(layer[:, 4:] - np.roll(layer[:, 4:], -1, axis=1))
                for bit in range(4):
                    out[ix[outside(edges[:, bit], self.tangent_mm)]] |= 1 << (15 + bit)
        return out

    def evaluate(self, mesh, audit):
        """Grade volume-equivalent size, mean of 12 edges, distinct actual
        edges, and wall-normal first spacing separately. Only roundoff near
        an exact prescribed limit uses a tolerance (1e-11 mm)."""
        v, c, layer, f, m = mesh

        def assess(values, pair):
            ok = (values >= pair[0] - 1.0e-11) & (values <= pair[1] + 1.0e-11)
            return dict(
                target=list(pair),
                n=ok.size,
                in_range=int(ok.sum()),
                pass_pct=float(100.0 * np.mean(ok)),
                **hx.summary(values),
            )

        idx = layer == 0
        core = c[idx]
        if (
            not len(core)
            or np.shape(audit) != (len(layer), 5)
            or not np.isfinite(audit).all()
            or (audit[:, [1, 4]] <= 0.0).any()
        ):
            raise ValueError("Expected audited positive Hex8 volumes")
        avg = np.zeros(len(core))
        keys = np.empty((12, len(core)), np.int64)
        for i, (a, b) in enumerate(EDGES):
            avg += hx.norm(v[core[:, a]] - v[core[:, b]]) / 12.0
            keys[i] = edge_keys(core[:, a], core[:, b])
        u = np.unique(keys)
        del keys
        e = hx.norm(v[u >> 32] - v[u & 0xFFFFFFFF])
        nodes, wall = columns(c, layer)
        heights = hx.norm(np.diff(v[nodes], axis=0))
        t = np.unique(edge_keys(wall, np.roll(wall, 1, axis=1)))
        x = v[wall]
        y = v[nodes[1, np.searchsorted(nodes[0], wall)]]
        normal = hx.unit(np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]))
        first = np.einsum("ij,ij->i", normal, (x - y).mean(1))
        result = dict(
            core_equivalent_mm=assess(np.cbrt(audit[idx, 1]), self.core_mm),
            core_mean_edge_mm=assess(avg, self.core_mm),
            core_edges_mm=assess(e, self.core_mm),
            wall_edges_mm=assess(hx.norm(v[t >> 32] - v[t & 0xFFFFFFFF]), self.tangent_mm),
            first_edge_mm=assess(heights[0], self.first_mm),
            first_normal_mm=assess(first, self.first_mm),
            layers=int(layer.max()),
            layer_count_ok=bool(self.layers[0] <= layer.max() <= self.layers[1]),
            growth=assess(heights[1:] / heights[:-1], self.growth) if len(heights) > 1 else None,
        )
        measures = ("core_equivalent_mm", "wall_edges_mm", "first_normal_mm", "growth")
        result["sizing_pass"] = bool(
            result["layer_count_ok"]
            and all(
                result[k] is not None and result[k]["n"] == result[k]["in_range"] for k in measures
            )
        )
        return result


REGULAR = Window()
HIGH_RESOLUTION = Window((0.5, 0.8), (0.4, 0.6), (0.08, 0.10), (5, 6), (1.2, 1.2))


@dataclass
class Fit:
    """Constraints for hex_optimize.relocate, with explicit user weights.

    point rows are [x,y,z, nx,ny,nz, point_stiffness, plane_stiffness].
    landmark rows prepend the four outer-face interpolation weights to
    that same tuple. cell rows weight the FSI, general, and size losses.
    Core weights act separately on the volume-equivalent length, the
    mean of 12 edge lengths and the average of 12 individual edge losses.
    A positive focus_mm selects a Cauchy loss instead of pseudo-Huber.
    """

    core_mm: tuple[float, float] = (0.8, 1.0)
    tangent_mm: tuple[float, float] = (0.5, 0.8)
    min_cosine: float = 0.0
    core_weight: float = 0.0
    tangent_weight: float = 0.0
    normal_weight: float = 0.0
    soft_mm: float = 0.0
    mean_weight: float = 0.0
    edge_weight: float = 0.0
    focus_mm: float = 0.0
    min_scaled: float = 0.0
    min_warpage: float = 0.0
    min_angle_deg: float = 0.0
    guard_weight: float = 0.0
    guard_edges_mm: tuple[float, float] = (0.0, 0.0)
    edge_barrier: float = 0.0
    point: np.ndarray | None = None
    cell: np.ndarray | None = None
    host: np.ndarray | None = None
    landmark: np.ndarray | None = None

    def write(self, path, n, m, levels):
        p = np.array(
            [
                *self.core_mm,
                *self.tangent_mm,
                self.min_cosine,
                self.core_weight,
                self.tangent_weight,
                self.normal_weight,
                self.soft_mm,
                self.mean_weight,
                self.edge_weight,
                self.focus_mm,
                self.min_scaled,
                self.min_warpage,
                self.min_angle_deg,
                self.guard_weight,
                *self.guard_edges_mm,
                self.edge_barrier,
            ],
            "<f8",
        )
        if (
            p.shape != (19,)
            or not np.isfinite(p).all()
            or not 0 < p[0] <= p[1]
            or not 0 < p[2] <= p[3]
            or not 0 <= p[4] <= 1.0
            or np.any(p[5:] < 0.0)
            or (p[8] > 0.0 and p[11] > 0.0)
            or max(p[12:14]) > 1.0
            or p[14] > 90.0
            or (p[18] > 0.0 and not 0.0 < p[16] <= p[17])
        ):
            raise ValueError("Invalid physical fit weights or bounds")
        pt = np.zeros((n, 8)) if self.point is None else np.asarray(self.point)
        if self.cell is None:
            c = np.zeros((m, 3))
            c[:, 2] = 1.0
        else:
            c = np.asarray(self.cell)
        index = np.empty(0, "i4") if self.host is None else np.asarray(self.host)
        lm = np.empty((0, 12)) if self.landmark is None else np.asarray(self.landmark)
        if (
            pt.shape != (n, 8)
            or c.shape != (m, 3)
            or index.ndim != 1
            or index.dtype.kind not in "iu"
            or index.size >= 2**31
            or lm.shape != (len(index), 12)
            or not all(np.isfinite(a).all() for a in (pt, c, lm))
            or (pt[:, 6:] < 0.0).any()
            or (c < 0.0).any()
            or (lm[:, 10:] < 0.0).any()
            or (lm[:, :4] < -1.0e-8).any()
            or not np.allclose(lm[:, :4].sum(1), 1.0, rtol=0.0, atol=1.0e-8)
            or np.any(index < 0)
            or np.any(index >= m)
            or (levels[index] == 0).any()
        ):
            raise ValueError("Invalid point, cell or correspondence coefficients")
        for attachment in (pt, lm[:, 4:]):
            if not np.allclose(hx.norm(attachment[attachment[:, 7] > 0.0, 3:6]), 1.0, atol=1.0e-7):
                raise ValueError("Expected unit target normals")
        order = np.argsort(index, kind="stable")
        off = np.r_[0, np.cumsum(np.bincount(index.astype(int), minlength=m))]
        with path.open("wb") as f:
            np.array([4, n, m, len(index)], "<i4").tofile(f)
            p.tofile(f)
            np.ascontiguousarray(pt, "<f8").tofile(f)
            np.ascontiguousarray(c, "<f8").tofile(f)
            off.astype("<i4").tofile(f)
            np.ascontiguousarray(lm[order], "<f8").tofile(f)
