"""Adaptive all-quad disk schedules and direct Hex8 O-grid reconstruction.

An ordered sequence of outer wall contours represents a single tube block.
Each contour is sampled by arclength. A transported seam avoids arbitrary
twists if the input loops were rotated or reversed independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from . import hex_layers as hl
from . import hex_variational as hv
from .hex_sections import Section, _bands
from .hex_sweep import Sweep, assemble


def adaptive_sweep(
    perimeters_mm, pitch_mm, *, aspect=None, rings=2, anchors=None, penalty=0.12, separate=True
):
    """Choose a lowest-cost admissible sequence of rectangular hub subdivisions.

    Anchors pin complete sections, e.g. transverse counts required at a
    shared endpoint. A transition changes one axis by two subdivisions.
    Quiet spans separate transitions and protect both end contours.
    """
    p = np.asarray(perimeters_mm, dtype=float)
    if p.ndim != 1 or len(p) < 2:
        raise ValueError("At least two perimeter samples are required")
    r = np.broadcast_to(1.0 if aspect is None else np.asarray(aspect, float), p.shape)
    h = np.broadcast_to(np.asarray(pitch_mm, float), p.shape)
    if (
        not np.isfinite([p, h, r]).all()
        or np.any(p <= 0)
        or np.any(h <= 0)
        or np.any(r <= 0)
        or type(rings) is not int
        or not 1 <= rings <= 128
        or not 0.0 <= penalty < 1.0e6
        or np.any(p / h > 32000)
    ):
        raise ValueError("Invalid axial size field, aspect or ring count")
    anchors = {} if anchors is None else dict(anchors)
    for k, d in anchors.items():
        if (
            type(k) is not int
            or not 0 <= k < len(p)
            or not isinstance(d, Section)
            or d.layers != rings
            or min(d.width, d.height) < 3
        ):
            raise ValueError("Invalid section anchor")
    parity = {(d.width % 2, d.height % 2) for d in anchors.values()}
    if len(parity) > 1:
        raise ValueError("Section anchor parities differ")
    a, b = next(iter(parity), (0, 0))
    ideal = np.column_stack([r, np.ones_like(r)]) * (p / (2 * h * (1 + r)))[:, None]
    candidates = set()

    def around(k, j):
        return range(
            max(4 - j, 2 * int(round((k - j) / 2)) + j - 4),
            max(4 - j, 2 * int(round((k - j) / 2)) + j) + 5,
            2,
        )

    for w, d in ideal:
        candidates.update((i, j) for i in around(w, a) for j in around(d, b))
    candidates.update((d.width, d.height) for d in anchors.values())
    # Include the minimum-change connecting path between distant anchors.
    for (_, u), (_, v) in pairwise(sorted(anchors.items())):
        n = (abs(u.width - v.width) + abs(u.height - v.height)) // 2
        for j in range(1, n):
            dw = round(j * abs(u.width - v.width) / (2 * n))
            candidates.add(
                (
                    u.width + int(np.sign(v.width - u.width)) * 2 * dw,
                    u.height + int(np.sign(v.height - u.height)) * 2 * (j - dw),
                )
            )
    back = []
    costs = {}
    for k, target in enumerate(ideal):
        options = [(anchors[k].width, anchors[k].height)] if k in anchors else sorted(candidates)
        stage = {}
        parent = {}
        for i, j in options:
            cost = (i - target[0]) ** 2 + (j - target[1]) ** 2 + 0.75 * (i + j - target.sum()) ** 2
            if not k:
                stage[i, j, False] = cost
                continue
            stationary = [(costs[i, j, q], (i, j, q)) for q in (False, True) if (i, j, q) in costs]
            if stationary:
                prev, key = min(stationary)
                parent[i, j, False] = key
                stage[i, j, False] = prev + cost
            if k == 1 or k == len(p) - 1:
                continue
            choices = [
                (costs[x, y, q], (x, y, q))
                for x, y in ((i - 2, j), (i + 2, j), (i, j - 2), (i, j + 2))
                for q in ((False,) if separate else (False, True))
                if (x, y, q) in costs
            ]
            if choices:
                prev, key = min(choices)
                parent[i, j, True] = key
                stage[i, j, True] = prev + cost + penalty
        if not stage:
            raise ValueError("Not enough rows for the requested anchor transitions")
        back.append(parent)
        costs = stage
    key = min(costs, key=costs.get)
    schedule = []
    for k in range(len(back) - 1, -1, -1):
        schedule.append(Section(key[0], key[1], rings))
        if k:
            key = back[k][key]
    rows = tuple(reversed(schedule))
    return Sweep(
        rows,
        {
            i: (
                (min(a.width, b.width) if a.width != b.width else min(a.height, b.height)) // 2 - 1,
            )
            for i, (a, b) in enumerate(pairwise(rows))
            if a != b
        },
    )


def _unit(x):
    d = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(d < 1.0e-11):
        raise ValueError("Degenerate contour or sweep direction")
    return x / d


@dataclass
class _Ring:
    v: np.ndarray
    s: np.ndarray
    normal: np.ndarray
    phase: float = 0.0

    def at(self, u):
        t = (u + self.phase) % 1.0
        return np.stack([np.interp(t, self.s, self.v[:, i]) for i in range(3)], axis=-1)


def _frames(contours):
    if len(contours) < 2:
        raise ValueError("Need at least two wall contours")
    curves = []
    for contour in contours:
        x = np.asarray(contour, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or len(x) < 4 or not np.isfinite(x).all():
            raise ValueError("Invalid outer ring")
        x = x[:-1] if np.linalg.norm(x[0] - x[-1]) < 1.0e-10 else x
        if len(x) < 4 or np.any(np.linalg.norm(x - np.roll(x, 1, axis=0), axis=1) < 1.0e-10):
            raise ValueError("Duplicate or insufficient contour points")
        curves.append(x)

    def centroid(x):
        y = np.roll(x, 1, axis=0)
        return np.average((x + y) * 0.5, weights=np.linalg.norm(x - y, axis=1), axis=0)

    center = np.array([centroid(x) for x in curves])
    axial = _unit(np.gradient(center, axis=0))
    prev = axial[0]
    rings = []
    widths = []
    spans = []
    for k, (x, d) in enumerate(zip(curves, axial)):
        z = x - center[k]
        n = _unit(np.cross(z, np.roll(z, -1, axis=0)).sum(0))
        if abs(n @ d) < 0.2:
            raise ValueError("Contours must span the section transversely")
        if n @ d < 0:
            x = x[::-1]
            n = -n
        if k in (0, len(curves) - 1) and np.max(abs(z @ n)) > 1.0e-6:
            raise ValueError("Open end contours must be planar")
        if k == 0:
            e = x[0] - center[k]
        else:
            # Minimal rotation between successive normal planes.
            axis = np.cross(prev, n)
            if prev @ n < -0.95:
                raise ValueError("Abrupt fold in contour normals")
            e = e + np.cross(axis, e) + np.cross(axis, np.cross(axis, e)) / (1.0 + prev @ n)
        e = _unit(e - n * (e @ n))
        prev = n
        t = np.cross(n, e)
        widths.append(np.ptp(z @ e) / np.ptp(z @ t))
        x = np.vstack([x, x[0]])
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        spans.append(s[-1])
        # Pick the positive e-ray crossing with maximal distance.
        y = (x - center[k]) @ t
        ids = np.flatnonzero((y[:-1] <= 0) & (y[1:] > 0))
        if not len(ids):
            raise ValueError("No forward seam in contour")
        frac = -y[ids] / (y[ids + 1] - y[ids])
        dist = (x - center[k]) @ e
        i = np.argmax((1.0 - frac) * dist[ids] + frac * dist[ids + 1])
        j = ids[i]
        phase = ((1.0 - frac[i]) * s[j] + frac[i] * s[j + 1]) / s[-1]
        rings.append(_Ring(x, s / s[-1], n, phase))
    return rings, center, np.array(spans), np.array(widths)


def _sample(rings, z, u, delta, depth):
    """Interpolate on the ruled outer surface and build a unit inward column."""
    z = np.asarray(z)
    base = np.minimum(len(rings) - 2, np.floor(z).astype(int))
    result = np.empty((len(z), 3))
    interior = np.empty_like(result)
    # Group the possibly warped row by its two supporting contours.
    for j in np.unique(base):
        ix = np.flatnonzero(base == j)
        f = (z[ix] - j)[:, None]

        def values(p):
            return (1.0 - f) * rings[j].at(p) + f * rings[j + 1].at(p)

        q = u[ix]
        x = values(q)
        tangent = values(q + delta[ix]) - values(q - delta[ix])
        n = (1.0 - f) * rings[j].normal + f * rings[j + 1].normal
        result[ix] = x
        interior[ix] = x + depth * _unit(np.cross(n, tangent))
    return result, interior


def _geometry(rings, center, design, sweep, off, roots, pairs, amplitude):
    count = int(off[-1]) + sweep.rows[-1].size
    x = np.zeros((count + len(pairs), 3))
    w = np.zeros_like(x)
    z = np.zeros(len(x))
    s = np.zeros(len(x))
    ds = np.zeros(len(x))
    for j, d in enumerate(sweep.rows):
        wall = off[j] + d.boundary
        z[off[j] : off[j] + d.size] = j
        # Put the midpoint of the left-to-right span on the -y axis.
        s[wall] = (np.arange(d.n) - 0.5 * d.width) / d.n - 0.25
        ds[wall] = 0.48 / d.n
        w[wall], inner = _sample(rings, z[wall], s[wall], ds[wall], design.depth_mm)
        x[off[j] : off[j] + d.size] = d.interpolate(inner)
    for i, spans in sweep.locations.items():
        a, b = sweep.rows[i : i + 2]
        axis = int(a.height != b.height)
        direction = 1 if a.n < b.n else -1
        k = i + int(direction > 0)
        lines = _bands(sweep.rows[k], axis)[0]
        for j, start in enumerate(spans):
            loc = off[k] + lines[start + 2 * j : start + 2 * j + 5]
            profile = amplitude * direction * np.array([-0.35, 1.0, -0.7, 1.0, -0.35])
            x[loc] += profile[:, None, None] * (center[k + 1] - center[k - 1]) * 0.5
            z[loc] += profile[:, None]
    if len(pairs):
        x[count:] = x[pairs].mean(1)
        z[count:] = z[pairs].mean(1)
        ds[count:] = ds[pairs].mean(1)
        left, right = s[pairs].T
        s[count:] = left + 0.5 * ((right - left + 0.5) % 1.0 - 0.5)
    if np.min(ds[roots]) <= 0.0:
        raise ValueError("Incomplete wall parameterization")
    wall, x[roots] = _sample(rings, z[roots], s[roots], ds[roots], design.depth_mm)
    return x, wall


def rebuild(
    contours,
    design=hl.LayerDesign(),
    *,
    rings=2,
    pitch_mm=None,
    core_mm=None,
    anchors=None,
    penalty=0.12,
    iterations=8,
    threads=1,
    levels=1,
):
    """Generate a single block with graded straight layers, P0/P1 and wall 3.

    Return (points, cells, LayerID, boundary_quads, BoundaryID), sweep and
    diagnostics. For a multi-block assembly use adaptive_sweep with locked
    sections and hex_sweep.assemble; this routine does not infer bifurcations.
    """
    if (
        type(iterations) is not int
        or not 0 <= iterations <= 10000
        or type(levels) is not int
        or not 1 <= levels <= 16
        or core_mm is not None
        and (not np.isscalar(core_mm) or not np.isfinite(core_mm) or core_mm <= 0.0)
    ):
        raise ValueError("Invalid solve controls or core sizing")
    curves, center, perimeters, aspect = _frames(contours)
    pitch = design.tangent_mm if pitch_mm is None else pitch_mm
    schedule = adaptive_sweep(
        perimeters, pitch, aspect=aspect, rings=rings, anchors=anchors, penalty=penalty
    )
    off, _, _, pairs = schedule.topology()
    topology = assemble({"tube": schedule}, [], {("tube", 0): 1, ("tube", 1): 2})
    roots = np.unique(topology.wall)
    best = None
    tried = []
    for factor in (0.2, 0.30, 0.12, 0.4) if schedule.locations else (0.0,):
        x, w = _geometry(curves, center, design, schedule, off, roots, pairs, factor)
        args, _ = topology.stack(x, w, design)
        checks = hv.audit(*args[:2], threads)
        tried.append(
            dict(
                amplitude=factor,
                jacobian_lower_mm3=float(checks[:, 4].min()),
                min_corner_sj=float(checks[:, 0].min()),
            )
        )
        if np.min(checks) > 0 and (best is None or checks[:, 0].min() > best[0]):
            best = checks[:, 0].min(), args, factor
    if best is None:
        raise ValueError(
            "O-grid cannot certify this section schedule or wall depth. "
            "Check contour spacing, taper and narrow gaps"
        )
    _, args, amplitude = best
    v, c, layer, f, m = args
    free = np.ones(len(v), bool)
    free[c[layer > 0]] = False
    free[f] = False
    report = dict(
        rows=len(curves),
        rings=rings,
        transitions=len(schedule.locations),
        sections=[[d.width, d.height] for d in schedule.rows],
        locations={str(k): list(v) for k, v in schedule.locations.items()},
        perimeters_mm=perimeters.tolist(),
        target_pitch_mm=np.broadcast_to(pitch, perimeters.shape).tolist(),
        target_core_mm=core_mm,
        trials=tried,
        amplitude=amplitude,
    )
    if iterations:
        from .hex_guard import guard

        target = None if core_mm is None else np.eye(3) * core_mm
        y, solve = hv.optimize(
            v, c, free, target=target, iterations=iterations, threads=threads, levels=levels
        )
        y, accept = guard(v, y, c, layer, threads=threads)
        args = y, c, layer, f, m
        report.update(solve=solve, guard=accept)
    return args, schedule, report
