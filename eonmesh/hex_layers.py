"""Measure and rebuild conforming Q1 wall stacks. All inputs are in mm."""

from dataclasses import dataclass

import numpy as np

from . import centerline_hex as hx


@dataclass(frozen=True)
class LayerDesign:
    first_mm: float = 0.05
    tangent_mm: float = 0.5
    growth: float = 1.2
    layers: int = 10

    def __post_init__(self):
        if (
            type(self.layers) is not int
            or not 1 <= self.layers <= 128
            or not np.isfinite([self.first_mm, self.tangent_mm, self.growth]).all()
            or min(self.first_mm, self.tangent_mm) <= 0.0
            or self.growth < 1.0
            or not 1.0e-6 < self.depth_mm < 1000.0
        ):
            raise ValueError("Invalid wall sizing")

    @property
    def depth_mm(self):
        return float((self.first_mm * self.growth ** np.arange(self.layers)).sum())

    def heights(self, lengths):
        """Keep the first edge fixed and solve for the local geometric ratio.

        An interface shorter than n*h1 requires decreasing heights. Below the
        depth reached with r=0.9, scale the remaining layers together instead
        of producing an extremely small geometric tail. Do not silently move
        the interface or change the requested first edge.
        """
        h = np.asarray(lengths, dtype=float)
        target = self.depth_mm
        if (
            h.ndim != 1
            or not np.isfinite(h).all()
            or not len(h)
            or np.any(h <= self.first_mm + 1.0e-10)
            and self.layers > 1
            or self.layers == 1
            and np.any(abs(h - target) > 1.0e-9)
        ):
            raise ValueError("Insufficient or incompatible stack depth for fixed first edge")
        if self.layers == 1:
            return h[None, :].copy()
        k = np.arange(self.layers)[:, None]
        out = np.broadcast_to(self.first_mm * self.growth**k, (self.layers, len(h))).copy()
        local = abs(h - target) > 1.0e-10
        if local.any():
            a = h[local]
            lo = np.full_like(a, 0.9)
            hi = np.maximum(self.growth, (a / self.first_mm) ** (1.0 / (self.layers - 1)))
            for _ in range(48):
                r = (hi + lo) * 0.5
                narrow = self.first_mm * (r**k).sum(0) < a
                lo = np.where(narrow, r, lo)
                hi = np.where(narrow, hi, r)
            tail = (0.5 * (hi + lo)) ** k[1:]
            out[1:, local] = tail * ((a - self.first_mm) / tail.sum(0))
        if (out <= 0).any() or not np.allclose(out.sum(0), h, rtol=1.0e-10, atol=1.0e-10):
            raise ValueError("Could not construct positive wall spacing")
        return out


def columns(c, levels):
    """Trace shared nodes from wall (index 0) to core, independent of cell order."""
    n = int(levels.max())
    if n < 1 or n > 128:
        raise ValueError("Need 1 to 128 complete layers")
    ids = np.full(int(c.max()) + 1, -1, np.int32)
    rows = []
    wall = c[levels == 1, 4:]
    for j in range(1, n + 1):
        block = c[levels == j]
        if len(block) != len(wall) or not len(block):
            raise ValueError("Incomplete layer")
        a, b = block[:, 4:].ravel(), block[:, :4].ravel()
        if j == 1:
            rows.append(np.unique(a))
        ids[a] = b
        nxt = ids[rows[-1]]
        if (
            len(np.unique(nxt)) != len(rows[0])
            or (nxt < 0).any()
            or not np.array_equal(ids[a], b)
            or len(np.unique(a)) != len(rows[0])
        ):
            raise ValueError("Branched, missing or inconsistent stack")
        rows.append(nxt)
        ids[a] = -1
    nodes = np.stack(rows)
    if len(np.unique(nodes)) != nodes.size:
        raise ValueError("Overlapping layer nodes")
    return nodes, wall


def stack(v, c, wall, outer, f, m, steps):
    """Extrude outward from core. Outer points follow np.unique(wall) order.

    Wall quads must be outward oriented and the exposed rim edges must touch
    tagged terminal faces. Side quads inherit their physical boundary tags.
    """
    ids, rev = np.unique(wall, return_inverse=True)
    local = rev.reshape(-1, 4)
    if not len(ids) or outer.shape != (len(ids), 3):
        raise ValueError("Invalid wall point array")
    lines = local[:, [[0, 1], [1, 2], [2, 3], [3, 0]]].reshape(-1, 2)
    _, lookup, cnt = hx.unique(lines)
    if cnt.max() > 2:
        raise ValueError("Non-manifold wall")
    lines = lines[cnt[lookup] == 1]
    ports = np.zeros(len(v), "i4")
    ports[f] = m[:, None]
    port = ports[ids[lines]]
    if (port[:, 0] != port[:, 1]).any() or (port == 0).any():
        raise ValueError("Untagged or ambiguous rim")
    nc, nw, nf, count = len(c), len(wall), len(f), len(steps)
    if (
        not 1 <= count <= 128
        or steps.shape != (count, len(ids))
        or not np.isfinite(steps).all()
        or (steps <= 0.0).any()
    ):
        raise ValueError("Invalid layer heights")
    path = v[ids] - outer
    lengths = hx.norm(path)
    if not np.allclose(steps.sum(0), lengths, atol=1.0e-9, rtol=1.0e-10):
        raise ValueError("Layer heights do not reach the fixed core interface")
    V = np.empty((len(v) + count * len(ids), 3))
    C = np.empty((nc + count * nw, 8), "i4")
    F = np.empty((nf + len(lines) * count + nw, 4), "i4")
    M = np.empty(len(F), "i4")
    lev = np.zeros(len(C), "i4")
    V[: len(v)] = v
    C[:nc] = c
    F[:nf] = f
    M[:nf] = m
    prev = ids
    dist = np.vstack([np.zeros(len(ids)), np.cumsum(steps, axis=0)]) / lengths
    for j in range(count):
        nxt = len(v) + j * len(ids) + np.arange(len(ids), dtype="i4")
        V[nxt] = outer + path * dist[count - j - 1, :, None]
        sl = slice(nc + nw * j, nc + nw * (j + 1))
        C[sl, :4] = prev[local]
        C[sl, 4:] = nxt[local]
        lev[sl] = count - j
        sl = slice(nf + j * len(lines), nf + (j + 1) * len(lines))
        F[sl] = np.c_[prev[lines], nxt[lines[:, ::-1]]]
        M[sl] = port[:, 0]
        prev = nxt
    F[-nw:] = prev[local]
    M[-nw:] = hx.WALL
    return V, C, lev, F, M


def wall_fields(v, c, levels, faces, tags):
    """Physical quantities per Quad4. Port entries are zero, with owner -1.

    Match complete vertex sets, independent of boundary order or winding.
    Directions and normals come from the outward face of the first Hex8.
    """
    cols, wall = columns(c, levels)
    active = tags == hx.WALL
    n = len(wall)
    if np.count_nonzero(active) != n:
        raise ValueError("Mismatch between layer 1 and labelled wall")
    _, ids, counts = hx.unique(np.vstack([wall, faces[active]]))
    if len(counts) != n or not np.all(counts == 2) or len(np.unique(ids[:n])) != n:
        raise ValueError("Inconsistent wall quad set")
    order = np.argsort(ids[:n])[ids[n:]]
    loc = np.searchsorted(cols[0], wall)
    outer, inner, end = v[wall], v[cols[1, loc]], v[cols[-1, loc]]
    normal = hx.unit(np.cross(outer[:, 2] - outer[:, 0], outer[:, 3] - outer[:, 1]))
    first = (outer - inner).mean(1)
    first_mm = hx.norm(outer - inner)
    edges = hx.norm(np.roll(outer, -1, axis=1) - outer)
    tangents = np.c_[edges, hx.norm(np.roll(inner, -1, axis=1) - inner), first_mm]
    output = {}
    for name, values in {
        "WallTangentMean_mm": edges.mean(1),
        "WallTangentMin_mm": edges.min(1),
        "WallTangentMax_mm": edges.max(1),
        "FirstEdgeMean_mm": first_mm.mean(1),
        "FirstNormal_mm": np.einsum("ij,ij->i", first, normal),
        "DepthNormal_mm": np.einsum("ij,ij->i", (outer - end).mean(1), normal),
        "FirstEdgeRatio": tangents.max(1) / tangents.min(1),
    }.items():
        field = np.zeros(len(tags), "f4")
        field[active] = values[order]
        output[name] = field
    owner = np.full(len(tags), -1, "i4")
    owner[active] = np.flatnonzero(levels == 1)[order]
    output["FirstCellID"] = owner
    return output


def sizing(v, c, levels, design):
    cols, wall = columns(c, levels)
    length = hx.norm(v[cols[:-1]] - v[cols[1:]])
    depth = length.sum(0)
    ratio = length[1:] / length[:-1]
    x = v[wall]
    e = hx.norm(x[:, [1, 2, 3, 0]] - x)
    local = np.searchsorted(cols[0], wall)
    y = v[cols[1, local]]
    normal = hx.unit(np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]))
    projected = np.einsum("ij,ij->i", (x - y).mean(1), normal)
    inner = hx.norm(y[:, [1, 2, 3, 0]] - y)
    edges = np.column_stack([e, inner, length[0, local]])
    pairs = wall[:, [[0, 1], [1, 2], [2, 3], [3, 0]]].reshape(-1, 2)
    u, _, _ = hx.unique(pairs)
    tangent = hx.norm(v[u[:, 0]] - v[u[:, 1]])
    return dict(
        columns=len(depth),
        layers=len(length),
        wall_edges=len(tangent),
        target=dict(
            first_mm=design.first_mm,
            tangent_mm=design.tangent_mm,
            growth=design.growth,
            layers=design.layers,
            depth_mm=design.depth_mm,
            aspect=design.tangent_mm / design.first_mm,
        ),
        first_mm=hx.summary(length[0]),
        first_normal_projection_mm=hx.summary(projected),
        total_normal_projection_mm=hx.summary(
            np.einsum("ij,ij->i", (x - v[cols[-1, local]]).mean(1), normal)
        ),
        first_normal_within_10_percent=int(
            np.count_nonzero(abs(projected / design.first_mm - 1.0) <= 0.1)
        ),
        first_normal_below_half_target=int(np.count_nonzero(projected < 0.5 * design.first_mm)),
        first_ratio_within_10_percent=int(
            np.count_nonzero(
                abs((edges.max(1) / edges.min(1)) * design.first_mm / design.tangent_mm - 1.0)
                <= 0.1
            )
        ),
        first_layer_hex8=len(wall),
        tangent_mm=hx.summary(tangent),
        depth_mm=hx.summary(depth),
        first_edge_ratio=hx.summary(edges.max(1) / edges.min(1)),
        first_mean_tangent_over_first=hx.summary(e.mean(1) / length[0, local].mean(1)),
        growth=hx.summary(ratio) if len(ratio) else None,
        equal_first_1e_7_mm=int((abs(length[0] - design.first_mm) <= 1.0e-7).sum()),
        equal_depth_1e_7_mm=int((abs(depth - design.depth_mm) <= 1.0e-7).sum()),
        geometric_columns_1e_7=int(np.all(abs(ratio - design.growth) <= 1.0e-7, axis=0).sum()),
        below_unit_growth_columns=int(np.any(ratio < 1.0 - 1.0e-8, axis=0).sum()),
        tangent_within_10_percent=int((abs(tangent / design.tangent_mm - 1.0) <= 0.1).sum()),
        per_layer=[hx.summary(t) for t in length],
    )
