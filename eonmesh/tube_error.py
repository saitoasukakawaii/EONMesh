"""Bounds on radial error of Tri3/Tri6 traces against piecewise conical tubes."""

import math

import numpy as np

from .schema import EXTERIOR, WALL, keys, number
from .tri6 import CHILD, EDGES, PARAMETERS, bernstein, children

_LATTICE = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6
_SHAPE = np.column_stack([_LATTICE * (2 * _LATTICE - 1), 4 * np.prod(_LATTICE[:, EDGES], axis=2)])
_EPS = 1024 * np.finfo(float).eps
_BATCH = 2048


def settings(options):
    cfg = dict(
        max_depth=10,
        max_promotion_rounds=16,
        max_patches=3_000_000,
        relative_gap=0.0001,
        absolute_gap_m=1e-11,
    )
    keys(options, (), cfg)
    cfg.update(options)
    for name, lo, hi in (
        ("max_depth", 0, 20),
        ("max_promotion_rounds", 0, 128),
        ("max_patches", 1, 100_000_000),
    ):
        if type(cfg[name]) is not int or not lo <= cfg[name] <= hi:
            raise ValueError("invalid tube error limit " + name)
    for name in ("relative_gap", "absolute_gap_m"):
        cfg[name] = number(cfg[name], name, positive=False)
        if cfg[name] < 0:
            raise ValueError("negative tube error tolerance")
    return cfg


class TubeRadius:
    """Linear interpolation between stations, constant beyond both endpoints."""

    def __init__(self, stations):
        x, r, t = np.asarray(stations, dtype=float).T
        if (
            len(x) < 2
            or not np.isfinite(stations).all()
            or np.any(np.diff(x) <= 0)
            or r.min() <= 0
            or t.min() < 0
        ):
            raise ValueError("invalid analytic tube stations")
        self.x = x
        self.radii = {WALL: r, EXTERIOR: r + t}
        self.slope = {k: np.abs(np.diff(v) / np.diff(x)).max() for k, v in self.radii.items()}
        if not all(np.isfinite(v) for v in self.slope.values()):
            raise ValueError("nonfinite profile slope")

    def __call__(self, x, tag):
        return np.interp(x, self.x, self.radii[tag])

    def departure(self, x, tag):
        """Bound |r(sum(w*x))-sum(w*r(x))| for any convex weights.

        Subtract the secant on the control interval. The extrema of the
        remaining piecewise affine function occur at its knots or endpoints.
        """
        lo, hi = x.min(axis=1), x.max(axis=1)
        i, j = np.searchsorted(self.x, lo, side="right"), np.searchsorted(self.x, hi)
        result = np.zeros(len(lo))
        for k in np.flatnonzero(i < j):
            sl = slice(i[k], j[k])
            end = self([lo[k], hi[k]], tag)
            secant = np.interp(self.x[sl], [lo[k], hi[k]], end)
            v = self.radii[tag][sl] - secant
            result[k] = v.max(initial=0.0) - v.min(initial=0.0)
        return result


def _product():
    """Weights for products of two triangular degree-two Bernstein polynomials."""
    degree = (2 * PARAMETERS).astype(int)
    alpha = (degree[:, None] + degree[None]).reshape(36, 3)
    unique, index = np.unique(alpha, axis=0, return_inverse=True)
    scale = np.array([math.prod(math.factorial(int(i)) for i in a) / 24 for a in unique])
    weight = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    table = np.zeros((36, 15))
    rows = np.arange(36)
    table[rows, index.ravel()] = np.outer(weight, weight).ravel() * scale[index.ravel()]
    return table


_PRODUCT = _product()


def _upper(c, reference, tag, guard):
    """Bound the error on a complete control net using a signed quartic."""
    x = c[:, :, 0]
    r = reference(x, tag)
    scale = np.maximum(np.abs(c[:, :, 1:]).max(axis=(1, 2)), r.max(axis=1))
    yz, r = c[:, :, 1:] / scale[:, None, None], r / scale[:, None]
    # h = y^2 + z^2 - r^2. Elevate r to the same degree as h.
    h = ((yz @ yz.transpose(0, 2, 1)) - r[:, :, None] * r[:, None]).reshape(-1, 36) @ _PRODUCT
    radius = r @ _PRODUCT.reshape(6, 6, 15).sum(axis=1)
    # Solve h <= 2*d*r + d^2 and -h <= 2*d*r - d^2 coefficient-wise.
    # For d beyond the minimum radius fall back to |h|/r.
    pos, neg = np.maximum(h + _EPS, 0), np.maximum(_EPS - h, 0)
    outward = pos / (radius + np.sqrt(radius**2 + pos))
    inward = neg / (radius + np.sqrt(np.maximum(radius**2 - neg, 0)))
    bound = np.maximum(outward, inward).max(axis=1)
    loose = bound >= radius.min(axis=1)
    if loose.any():
        bound[loose] = ((np.abs(h[loose]) + _EPS) / radius[loose]).max(axis=1)
    out = scale * bound + reference.departure(x, tag) + guard
    if not np.isfinite(out).all():
        raise ValueError("nonfinite tube surface error bound")
    return out


def _batches(tags):
    for tag in (WALL, EXTERIOR):
        ids = np.flatnonzero(tags == tag)
        for start in range(0, len(ids), _BATCH):
            yield tag, ids[start : start + _BATCH]


def _extrusion(c, reference, tag):
    """Project nearly cylindrical patches onto an edge with a deviation bound.

    Map vertex k to j. The norm of the change in transverse coordinates
    is bounded by the largest change of the six Bernstein coefficients.
    Both reference radii lie in the same control interval, enlarged by
    the non-affine profile departure at either point.
    """
    y = c[:, :, 1:]
    delta = []
    for i, j in EDGES:
        k = 3 - i - j
        diff = y[:, [k, j + 3, k + 3]] - y[:, [j, j, i + 3]]
        delta.append(np.hypot(diff[:, :, 0], diff[:, :, 1]).max(axis=1))
    x = c[:, :, 0]
    variation = np.ptp(reference(x, tag), axis=1) + 2 * reference.departure(x, tag)
    return np.argmin(delta, axis=0), np.min(delta, axis=0) + variation


def _evaluate(nodes, reference, tag):
    q = _SHAPE @ nodes
    error = np.abs(np.linalg.norm(q[:, :, 1:], axis=2) - reference(q[:, :, 0], tag))
    return error.max(axis=1), _LATTICE[error.argmax(axis=1)]


def sampled_error(p, faces, tags, midpoints, reference):
    """Preserve the original 1/6 lattice measurement for comparison."""
    result = np.zeros(len(faces))
    for tag, ids in _batches(tags):
        nodes = np.concatenate([p[faces[ids]], midpoints[ids]], axis=1)
        result[ids], _ = _evaluate(nodes, reference, tag)
    return result


def measure(p, faces, tags, midpoints, reference, cfg, limit=None, *, used=0):
    """Bound each wall separately. Keep a witness in root barycentric coordinates."""
    if not isinstance(reference, TubeRadius):
        raise ValueError("surface error bound requires analytic tube stations")
    best = np.zeros(len(faces))
    witness = np.zeros((len(faces), 3))
    upper = np.zeros_like(best)
    sampled = np.zeros_like(best)
    visits = np.zeros(len(faces), dtype=np.int64)
    depth_max = 0
    count = 0

    def visit(ids, c, bary, cap, depth, branches):
        nonlocal depth_max, count
        count += len(ids)
        if used + count > cfg["max_patches"]:
            raise ValueError("tube surface error patch budget exceeded")
        np.add.at(visits, ids, 1)
        depth_max = max(depth, depth_max)
        if depth:
            q = c[:, :3]
            error = np.abs(np.linalg.norm(q[:, :, 1:], axis=2) - reference(q[:, :, 0], tag))
            value = error.max(axis=1)
            change = value > best[ids]
            np.maximum.at(best, ids, value)
            update = np.flatnonzero(change & (value == best[ids]))
            if len(update):
                _, first = np.unique(ids[update], return_index=True)
                rows = update[first]
                witness[ids[rows]] = bary[rows, error[rows].argmax(axis=1)]
        bound = np.minimum(cap, _upper(c, reference, tag, guard[ids]))
        gap = cfg["absolute_gap_m"] + cfg["relative_gap"] * best[ids]
        refine = bound > best[ids] + gap
        if limit is not None:
            # Always pursue ambiguous decisions, regardless of the display tolerance.
            refine = (best[ids] <= limit) & (refine | (bound > limit))
        if depth >= cfg["max_depth"]:
            refine[:] = False
        np.maximum.at(upper, ids[~refine], bound[~refine])
        todo = np.flatnonzero(refine)
        for k in range(0, len(todo), _BATCH // 4):
            rows = todo[k : k + _BATCH // 4]
            params = PARAMETERS[CHILD[:branches]] @ bary[rows, None]
            visit(
                np.repeat(ids[rows], branches),
                children(c[rows])[:, :branches].reshape(-1, 6, 3),
                params.reshape(-1, 3, 3),
                np.repeat(bound[rows], branches),
                depth + 1,
                branches,
            )

    extruded = 0
    guard = np.zeros(len(faces))
    for tag, ids in _batches(tags):
        nodes = np.concatenate([p[faces[ids]], midpoints[ids]], axis=1)
        sampled[ids], witness[ids] = _evaluate(nodes, reference, tag)
        best[ids] = sampled[ids]
        c = bernstein(nodes)
        guard[ids] = _EPS * (
            np.abs(c[:, :, 1:]).max(axis=(1, 2))
            + reference.slope[tag] * np.abs(c[:, :, 0]).max(axis=1)
        )
        edge, deviation = _extrusion(c, reference, tag)
        reduced = deviation <= guard[ids]
        if reduced.any():
            # The first two children cover the complete selected edge.
            # Keep the measured deviation in every descendant's upper bound.
            i, j = EDGES[edge[reduced]].T
            indices = np.column_stack([i, j, j, i + 3, j, i + 3])
            net = c[np.flatnonzero(reduced)[:, None], indices]
            guard[ids[reduced]] += deviation[reduced]
            extruded += len(i)
            visit(ids[reduced], net, np.eye(3)[indices[:, :3]], np.inf, 0, 2)
        if not reduced.all():
            bary = np.broadcast_to(np.eye(3), (len(ids), 3, 3))
            visit(ids[~reduced], c[~reduced], bary[~reduced], np.inf, 0, 4)
    if not count or not np.isfinite(best).all() or np.any(best > upper):
        raise ValueError("inconsistent tube surface error bound")
    fields = dict(
        SampledError_m=sampled,
        WitnessError_m=best,
        WitnessBarycentric=witness,
        ErrorUpperBound_m=upper,
        ErrorPatchCount=visits,
    )
    worst, measured = int(upper.argmax()), int(best.argmax())
    row = dict(
        wall_faces=int(np.count_nonzero(visits)),
        extruded_faces=extruded,
        patches=count,
        deepest_subdivision=depth_max,
        max_witness_m=float(best[measured]),
        witness_face=measured,
        witness_barycentric=witness[measured].tolist(),
        max_upper_bound_m=float(upper[worst]),
        upper_bound_face=worst,
        max_bracket_width_m=float((upper - best).max()),
        precision_unresolved=int(
            np.count_nonzero(upper > best + cfg["absolute_gap_m"] + cfg["relative_gap"] * best)
        ),
        exact_arithmetic_certificate=False,
    )
    return fields, row
