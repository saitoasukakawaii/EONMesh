"""Resample a fitted O-grid network without welding spatially close vessels.

This generates an *intermediate* volume. New connectivity comes from sweeps,
not from cell subdivision. The caller must fit, untangle and certify the
result before export. All lengths are in mm.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import centerline_hex as hx
from .hex_sections import Section
from .hex_sweep import End, Sweep, assemble


@dataclass
class Network:
    tubes: dict[str, Sweep]
    junctions: dict[str, tuple[End, ...]]
    openings: dict[tuple[str, int], int]

    @classmethod
    def parse(cls, data):
        if data["format"] != "EONMesh_Sweep_1":
            raise ValueError("Unsupported sweep data")
        tubes = {
            b["name"]: Sweep(
                tuple(Section(*r) for r in b["dims"]),
                {int(k): tuple(v) for k, v in b["locations"].items()},
            )
            for b in data["blocks"]
        }
        links = {b["name"]: tuple(End(*e) for e in b["ends"]) for b in data["junctions"]}
        ports = {(k, s): t for k, s, t in data["caps"]}
        if (len(tubes), len(links), len(ports)) != (
            len(data["blocks"]),
            len(data["junctions"]),
            len(data["caps"]),
        ):
            raise ValueError("Duplicate tube, junction or cap")
        return cls(tubes, links, ports)

    def as_dict(self):
        return dict(
            format="EONMesh_Sweep_1",
            blocks=[
                dict(
                    name=k,
                    dims=[[d.width, d.height, d.layers] for d in s.rows],
                    locations={str(j): list(v) for j, v in s.locations.items()},
                )
                for k, s in self.tubes.items()
            ],
            junctions=[
                dict(name=k, ends=[[e.tube, e.side, e.column, e.turns] for e in group])
                for k, group in self.junctions.items()
            ],
            caps=[[k, s, t] for (k, s), t in self.openings.items()],
        )

    def build(self):
        return assemble(self.tubes, self.junctions.values(), self.openings)

    def ranges(self):
        start = 0
        for name, tube in self.tubes.items():
            off, _, _, pairs = tube.topology()
            end = start + int(off[-1]) + tube.rows[-1].size + len(pairs)
            yield name, off + start, pairs + start, slice(start, end)
            start = end


def read_design(folder):
    """Read an authenticated EONMesh_Sweep_1 fitted model."""
    folder = Path(folder)
    info = json.loads((folder / "design.json").read_text("utf8"))
    for name in ("coordinates.npz", "sections.json"):
        if hx.sha(folder / name) != info["sha256"][name]:
            raise ValueError("Incorrect digest for " + name)
    network = Network.parse(json.loads((folder / "sections.json").read_text("utf8")))
    topo = refine_rims(network, info["rim_spans"]) if info.get("rim_spans") else network.build()
    if info.get("strips"):
        from .hex_strips import refine

        topo = refine(topo, info["strips"])
    with np.load(folder / "coordinates.npz", allow_pickle=False) as z:
        core = z["core_mm"]
        wall = z["wall_mm"]
    if (
        core.shape != (topo.cells.max() + 1, 3)
        or wall.shape != (len(np.unique(topo.wall)), 3)
        or not np.isfinite(core).all()
        or not np.isfinite(wall).all()
    ):
        raise ValueError("Invalid coordinate arrays")
    return network, topo, core, wall, info


def locks(network, counts, rings):
    """Build mutually compatible endpoint sections for cyclic Y junctions.

    Values are four subdivision counts per junction: chord height followed by
    widths of the three common patches, ordered like the incident vessels.
    """
    if set(network.junctions) != set(counts):
        raise ValueError("Missing or extra junction")
    result = {}
    links = {}
    for name, group in network.junctions.items():
        h, *width = counts[name]
        if (
            len(width) != 3
            or len(group) != 3
            or any(type(i) is not int or i <= 0 for i in [h, *width])
        ):
            raise ValueError("Invalid Y subdivision counts")
        ends = []
        for i, e in enumerate(group):
            w = width[i] + width[i - 1]
            result[e.tube, e.side] = (
                Section(h, w, rings) if (e.turns + 1 - e.side) % 2 else Section(w, h, rings)
            )
            ends.append(End(e.tube, e.side, width[i], e.turns))
        links[name] = tuple(ends)
    return result, links


def perimeters(net, topo, outer):
    """Outer loop lengths on each chart of the fitted model."""
    roots = np.unique(topo.wall)
    result = {}
    for name, off, _, _ in net.ranges():
        lengths = []
        for i, d in zip(off, net.tubes[name].rows):
            q = outer[np.searchsorted(roots, topo.local_to_global[i + d.boundary])]
            lengths.append(float(hx.norm(q - np.roll(q, 1, axis=0)).sum()))
        result[name] = np.array(lengths)
    return result


def _maps(net):
    result = {}
    for group in net.junctions.values():
        for e in group:
            d = net.tubes[e.tube].rows[-e.side]
            a = d.oriented(e.turns, not e.side)[0]
            j, k = np.unravel_index(a[0, e.column], d.hub.shape)
            result[e.tube, e.side] = (0, int(k)) if k not in (0, d.width) else (1, int(j))
    return result


def _axis(source, dest, knots):
    # Preserve the Y chord exactly. Blend that constraint into the next rows.
    u = np.linspace(0.0, 1.0, dest + 1)
    out = u.copy()
    for a, b, weight in knots:
        out += weight * (np.interp(u, [0.0, b, 1.0], [0.0, a, 1.0]) - u)
    return np.clip(out * source, 0.0, source)


def _bilinear(x, i, j):
    s = np.minimum(np.floor(i).astype(int), x.shape[1] - 2)
    t = np.minimum(np.floor(j).astype(int), x.shape[0] - 2)
    u = (i - s)[..., None]
    v = (j - t)[..., None]
    return (1.0 - v) * ((1.0 - u) * x[t, s] + u * x[t, s + 1]) + v * (
        (1.0 - u) * x[t + 1, s] + u * x[t + 1, s + 1]
    )


def _sample(src, dst, x, w, knots):
    a = _axis(src.width, dst.width, knots[0])
    b = _axis(src.height, dst.height, knots[1])
    u = np.r_[a[:-1], src.width + b[:-1], 2 * src.width + src.height - a[:0:-1], src.n - b[:0:-1]]
    if len(u) != dst.n:
        raise ValueError("Invalid section perimeter")
    result = np.empty((dst.size, 3))
    result[dst.hub] = _bilinear(x[src.hub], a[None, :], b[:, None])
    ring = x[src.rings]
    ring = np.concatenate((ring, ring[:, :1]), axis=1)
    h = np.linspace(0.0, src.layers, dst.layers + 1)[1:, None]
    result[dst.rings[1:]] = _bilinear(ring, u[None, :], h)
    i = u.astype(int)
    wall = w[i % src.n] + (u - i)[:, None] * (w[(i + 1) % src.n] - w[i % src.n])
    return result, wall


def resample(source, old, core, wall, destination, depth_mm, *, stations=None):
    """Map new section, annulus and seam indices to old logical coordinates.

    stations, if supplied, maps block names to old fractional row indices.
    New interior transition lines begin at the midpoints of their host
    lines. Untangling is needed for these initially degenerate elements.
    """
    if (
        source.openings != destination.openings
        or source.junctions.keys() != destination.junctions.keys()
        or list(source.tubes) != list(destination.tubes)
        or not 0.0 < depth_mm < 1000.0
    ):
        raise ValueError("Incompatible networks or wall depth")
    for name, g in source.junctions.items():
        if [(e.tube, e.side, e.turns) for e in g] != [
            (e.tube, e.side, e.turns) for e in destination.junctions[name]
        ]:
            raise ValueError("Cannot change end incidence or orientation")
    previous, current = _maps(source), _maps(destination)
    topo = destination.build()
    old_roots = np.unique(old.wall)
    local = topo.local_to_global
    x = np.empty((len(local), 3))
    w = np.full_like(x, np.nan)
    for (_, before, _, _), (name, after, pairs, section) in zip(
        source.ranges(), destination.ranges()
    ):
        first = source.tubes[name].rows
        last = destination.tubes[name].rows
        z = (
            np.linspace(0.0, len(first) - 1, len(last))
            if stations is None
            else np.asarray(stations[name], float)
        )
        if (
            z.shape != (len(last),)
            or z[0] != 0.0
            or z[-1] != len(first) - 1
            or not np.isfinite(z).all()
            or np.any(np.diff(z) <= 0)
        ):
            raise ValueError("Invalid axial stations")
        for j, (offset, d, t) in enumerate(zip(after, last, z)):
            knots = ([], [])
            for side, dist in enumerate((j, len(last) - j - 1)):
                if dist >= 5 or (name, side) not in previous:
                    continue
                axis, a = previous[name, side]
                dim = first[-side]
                span = dim.width if axis == 0 else dim.height
                k, b = current[name, side]
                dim = last[-side]
                width = dim.width if k == 0 else dim.height
                if k != axis:
                    raise ValueError("Incorrect seam direction")
                knots[axis].append((a / span, b / width, (1.0 - dist / 5.0) ** 2))
            lo = int(np.floor(t))
            r = x[offset : offset + d.size]
            rim = offset + d.boundary
            r.fill(0.0)
            w[rim] = 0.0
            for i, weight in ((lo, 1.0 - (t - lo)), (lo + 1, t - lo)):
                if not weight:
                    continue
                a = first[i]
                ids = old.local_to_global[before[i] : before[i] + a.size]
                v, out = _sample(
                    a, d, core[ids], wall[np.searchsorted(old_roots, ids[a.boundary])], knots
                )
                r += v * weight
                w[rim] += out * weight
        if len(pairs):
            extra = slice(section.stop - len(pairs), section.stop)
            x[extra] = x[pairs].mean(1)
            w[extra] = w[pairs].mean(1)
    # A Y interface must coincide by construction, even before merging.
    merged = np.empty((local.max() + 1, 3))
    merged[local] = x
    surface = np.full_like(merged, np.nan)
    surface[local] = w
    roots = np.unique(topo.wall)
    if (
        not np.isfinite(merged).all()
        or not np.isfinite(surface[roots]).all()
        or np.max(np.abs(merged[local] - x)) > 1.0e-7
        or not np.allclose(w, surface[local], rtol=0.0, atol=1.0e-7, equal_nan=True)
    ):
        raise ValueError("Inconsistent Y seam parameterization")
    vec = merged[roots] - surface[roots]
    length = hx.norm(vec)
    if np.min(length) < 1.0e-8:
        raise ValueError("Collapsed wall column")
    merged[roots] = surface[roots] + depth_mm * vec / length[:, None]
    return topo, merged, surface[roots]


def refine_rims(network, plan, *, coordinates=None):
    """Add axial sheets at the wall of selected two-interval regular spans.

    The inside ring remains coarse. The next ring uses the conforming 2:4
    template and the remaining rings are swept in four steps. Returning
    connectivity alone also allows reproduction from fitted coordinates.
    """
    from .hex_sweep import Topology

    mesh = network.build()
    if set(plan) - set(network.tubes):
        raise ValueError("Unknown tube in rim refinement")
    n = int(mesh.local_to_global.max()) + 1
    cells = []
    skin = []
    zone = []
    labels = []
    local = mesh.local_to_global
    points = []
    outer = []
    wall_ids = []
    roots = np.unique(mesh.wall)
    if coordinates is not None:
        v, w = coordinates
        if v.shape != (n, 3) or w.shape != (len(roots), 3):
            raise ValueError("Invalid coordinate arrays")
        points.append(v)
        outer.append(w)
        wall_ids.append(roots)
    nc = nw = cellstart = facestart = 0

    def stack(a, b, c, d):
        top = np.column_stack((a, b, c, d))
        return np.column_stack((top, np.roll(top, -1, axis=0)))

    for i, (name, off, _, _) in enumerate(network.ranges(), 1):
        tube = network.tubes[name]
        sites = plan.get(name, ())
        rows = tube.rows
        if any(
            type(k) is not int
            or k < 0
            or k + 2 >= len(rows)
            or rows[k] != rows[k + 1]
            or rows[k] != rows[k + 2]
            or rows[k].layers < 2
            for k in sites
        ) or np.any(np.diff(sites) < 2):
            raise ValueError("Refinement requires disjoint pairs of regular spans with two rings")
        changes = set(sites)
        j = 0
        while j < len(rows) - 1:
            d = rows[j]
            if j not in changes:
                if d == rows[j + 1]:
                    length = len(d.quads)
                    per = d.n
                else:
                    from .hex_sections import connect

                    block, q, _ = connect(d, rows[j + 1], tube.locations.get(j))
                    length, per = len(block), len(q)
                cells.append(mesh.cells[nc : nc + length])
                skin.append(mesh.wall[nw : nw + per])
                nc += length
                nw += per
                j += 1
                continue
            face = d.width * d.height
            for k in range(2):
                cells.append(mesh.cells[nc : nc + face])
                nc += len(d.quads)
                nw += d.n
            rings = local[off[j : j + 3, None, None] + d.rings]
            a, b, c = rings[:, 0, :]
            h, f, e = rings[:, 1:, :]
            size = d.n * (1 + 2 * d.layers)
            middle = np.arange(n, n + d.n, dtype="i4")
            left, right = np.arange(n + d.n, n + size, dtype="i4").reshape(2, d.layers, d.n)
            n += size
            if coordinates is not None:
                points.extend(
                    [
                        0.5 * (v[b] + v[f[0]]),
                        (0.5 * (v[h] + v[f])).reshape(-1, 3),
                        (0.5 * (v[e] + v[f])).reshape(-1, 3),
                    ]
                )
                for edge, adjacent in ((left, h), (right, e)):
                    wall_ids.append(edge[-1])
                    u = w[np.searchsorted(roots, adjacent[-1])]
                    outer.append(0.5 * (u + w[np.searchsorted(roots, f[-1])]))
            cells.extend(
                [
                    stack(a, b, middle, h[0]),
                    stack(b, c, e[0], middle),
                    stack(middle, e[0], right[0], f[0]),
                    stack(h[0], middle, f[0], left[0]),
                ]
            )
            for r, s in zip((h, left, f, right), (left, f, right, e)):
                for layer in range(1, d.layers):
                    cells.append(stack(r[layer - 1], s[layer - 1], s[layer], r[layer]))
                skin.append(np.column_stack((r[-1], np.roll(r[-1], -1), np.roll(s[-1], -1), s[-1])))
            j += 2
        zone.append(np.full(sum(map(len, cells[cellstart:])), i, "u2"))
        labels.append(np.full(sum(map(len, skin[facestart:])), i, "u2"))
        cellstart = len(cells)
        facestart = len(skin)
    if nc != len(mesh.cells) or nw != len(mesh.wall):
        raise ValueError("Incomplete refinement schedule")
    result = Topology(
        np.vstack(cells),
        np.vstack(skin),
        mesh.caps,
        mesh.labels,
        np.concatenate(zone),
        np.concatenate(labels),
        np.r_[local, np.arange(int(local.max()) + 1, n, dtype="i4")],
    )
    if coordinates is None:
        return result
    ids = np.concatenate(wall_ids)
    if not np.array_equal(np.sort(ids), np.unique(result.wall)):
        raise ValueError("Wall refinement mismatch")
    return result, np.vstack(points), np.vstack(outer)[np.argsort(ids)]
