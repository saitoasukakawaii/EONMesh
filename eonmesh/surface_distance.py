"""Conservative directed distance bounds between unions of planar triangles.

The nearest-face tree supplies direction and witness candidates. Acceptance
uses explicit points on one convex target triangle per source subtriangle.
Cut locations may be approximate. Coverage does not depend on their optimality.
"""

import numpy as np

from .schema import keys, number
from .surface_match import Match, NoMatch, project
from .tri6 import CHILD, PARAMETERS

_BATCH = 2048
_EPS = 512 * np.finfo(float).eps
_SAMPLES = np.vstack([np.full(3, 1 / 3), PARAMETERS])


class Deviation(ValueError):
    """Failing source probes, indexed within one wall, in input units."""

    def __init__(self, message, faces, points):
        super().__init__(message)
        self.faces = faces
        self.points = points
        self.direction = None


def settings(raw):
    cfg = dict(max_depth=20, max_patches=3_000_000)
    keys(raw, (), (*cfg, "max_uncertainty", "max_match_angle_deg", "max_search_nodes"))
    cfg.update(raw)
    for name, lo, hi in (("max_depth", 0, 36), ("max_patches", 1, 100_000_000)):
        if type(cfg[name]) is not int or not lo <= cfg[name] <= hi:
            raise ValueError("invalid surface distance limit " + name)
    if "max_uncertainty" in cfg:
        cfg["max_uncertainty"] = number(cfg["max_uncertainty"], "max_uncertainty", positive=False)
        if cfg["max_uncertainty"] < 0:
            raise ValueError("negative distance uncertainty")
    if "max_match_angle_deg" in cfg:
        value = number(cfg["max_match_angle_deg"], "max_match_angle_deg", positive=False)
        if not 0 <= value <= 180:
            raise ValueError("invalid surface match angle")
        cfg["max_match_angle_deg"] = value
        work = cfg.setdefault("max_search_nodes", 50_000_000)
        if type(work) is not int or not 1 <= work <= 500_000_000:
            raise ValueError("invalid surface normal search limit")
    elif "max_search_nodes" in cfg:
        raise ValueError("max_search_nodes requires max_match_angle_deg")
    return cfg


def _to_triangle(x, y):
    """The maximum corner distance bounds the whole source triangle."""
    distances, bary, _ = project(x, y)
    return distances.max(axis=1), bary


def _bound(x, candidates, triangles, goal):
    """Minimize the corner bound over targets near this subtriangle."""
    chosen = candidates[:, 0].copy()
    upper, bary = _to_triangle(x, triangles[chosen])
    # Duplicates are frequent on unchanged or nested facets.
    for j in range(1, candidates.shape[1]):
        ids = np.flatnonzero(
            (upper > goal) & np.all(candidates[:, :j] != candidates[:, j, None], axis=1)
        )
        if len(ids):
            value, _ = _to_triangle(x[ids], triangles[candidates[ids, j]])
            better = ids[value < upper[ids]]
            chosen[better] = candidates[better, j]
            upper[ids] = np.minimum(upper[ids], value)
    return upper, bary, chosen


def _plan(bary, depth, active):
    """Partition along a target edge projected onto the source plane.

    In each triangle one corner lies on the opposite side from the other
    two. Connect two points on its incident sides and triangulate the
    remainder. Periodic four-way splits guarantee geometric progress.
    """
    kind = np.zeros(len(bary), dtype=np.uint8)
    if not len(active):
        return kind, np.empty((0, 2))
    kind[active] = 1
    bary = bary[active]
    hi = bary.max(axis=1)
    lo = bary.min(axis=1)
    strength = np.minimum(hi, -lo)
    axis = strength.argmax(axis=1)
    b = bary[np.arange(len(bary)), :, axis]
    split = (strength.max(axis=1) > _EPS * (hi - lo).max(axis=1)) & (depth % 4 != 3)
    idx = np.flatnonzero(split)
    ratio = np.empty((0, 2))
    if len(idx):
        b = b[idx]
        lone = np.where((b > 0).sum(axis=1) == 1, b.argmax(axis=1), b.argmin(axis=1))
        order = (lone[:, None] + np.arange(3)) % 3
        w = np.take_along_axis(b, order, axis=1)
        ratio = np.clip(w[:, :1] / (w[:, :1] - w[:, 1:]), 0.0, 1.0)
        kind[active[idx]] = lone + 2
    return kind, ratio


def _partition(x, kind, ratio):
    """Visit edge cuts then four-way cuts, preserving row order within each."""
    idx = np.flatnonzero(kind >= 2)
    if len(idx):
        order = (kind[idx, None] - 2 + np.arange(3)) % 3
        q = x[idx[:, None], order]
        ends = q[:, :1] + ratio[:, :, None] * (q[:, 1:] - q[:, :1])
        net = np.concatenate([q, ends], axis=1)
        yield idx, net[:, [[0, 3, 4], [3, 1, 2], [3, 2, 4]]]
    idx = np.flatnonzero(kind == 1)
    if len(idx):
        yield idx, (PARAMETERS @ x[idx])[:, CHILD]


def _frame(a, f, b, g):
    used = (a[np.unique(f)], b[np.unique(g)])
    origin = np.minimum(*(p.min(axis=0) for p in used))
    span = float((np.maximum(*(p.max(axis=0) for p in used)) - origin).max())
    if not np.isfinite(span) or span <= 0:
        raise ValueError("invalid surface distance scale")
    return origin, span


def directed(source, target, limit, controls, *, trace=None):
    """Upper bound every point of source, in the native units of both walls."""
    cfg = settings(controls)
    limit = number(limit, "max_deviation", positive=False)
    if limit < 0:
        raise ValueError("negative deviation")
    if len(source.f) > cfg["max_patches"]:
        raise ValueError("surface distance patch budget exhausted: too many source faces")
    origin, span = _frame(source.p, source.f, target.p, target.f)
    # Use the same local frame for the tree as for the upper bound. Adding
    # a large world offset to intermediate samples can move them off a plane.
    a = (source.p - origin) / span
    target = target.local(origin, span)
    b = target.p[target.f]
    match = Match(a[source.f], b, cfg) if "max_match_angle_deg" in cfg else None
    used_angle = 0.0
    count = deepest = 0
    witness = None
    angle = sampled = greatest = upper = 0.0
    slack = 1e-12 * span

    def query(samples, owners):
        d, candidates, closest = target.query(samples.reshape(-1, 3))
        nearest_centroid = candidates[:: len(_SAMPLES)].copy()
        if match is not None:
            probes = samples.reshape(-1, 3)
            faces = np.repeat(owners, len(_SAMPLES))
            try:
                match.restrict(probes, faces, d, candidates, closest, limit / span)
            except NoMatch as exc:
                raise Deviation(
                    str(exc), faces[exc.rows], probes[exc.rows] * span + origin
                ) from exc
        return d, candidates, closest, nearest_centroid

    if "max_uncertainty" in cfg:
        # Prime the global lower estimate before depth-first processing.
        # A distant maximum may lie in a completely different root batch.
        for k in range(0, len(source.f), _BATCH):
            x = a[source.f[k : k + _BATCH]]
            d = query(_SAMPLES @ x, np.arange(k, k + len(x)))[0]
            greatest = max(greatest, float(d.max() * span))

    def visit(x, owners, depth, prior):
        nonlocal count, deepest, witness, angle, sampled, greatest, upper, used_angle
        count += len(x)
        deepest = max(deepest, depth)
        if count > cfg["max_patches"]:
            raise ValueError(f"surface distance patch budget exhausted: source face {owners[0]}")
        samples = _SAMPLES @ x
        d, candidates, closest, nearest = query(samples, owners)
        if depth == 0:
            # Keep the original nearest-centroid normal diagnostic even if
            # the distance policy substitutes another target for that probe.
            dot = np.einsum("ij,ij->i", source.n[owners], target.n[nearest])
            angle = max(angle, float(np.degrees(np.arccos(np.clip(dot.min(), -1, 1)))))
        d = d.reshape(len(x), -1)
        candidates = candidates.reshape(d.shape)
        j = int(d.argmax())
        r, c = divmod(j, d.shape[1])
        value = float(d[r, c] * span)
        if depth == 0:
            sampled = max(sampled, value)
        if value > limit + slack:
            where = "sampled" if not depth else "continuous"
            rows, cols = np.nonzero(d * span > limit + slack)
            raise Deviation(
                f"{where} deviation: source face {owners[r]} measured {value:g} > {limit:g}",
                owners[rows],
                samples[rows, cols] * span + origin,
            )
        if witness is None or value > witness["distance"]:
            if trace is not None:
                trace.witness(owners[r], candidates[r, c], samples[r, c], closest[j])
            witness = dict(
                distance=value,
                source_triangle=int(owners[r]),
                target_triangle=int(candidates[r, c]),
                source_point=(samples[r, c] * span + origin).tolist(),
                target_point=(closest[j] * span + origin).tolist(),
            )
        greatest = max(greatest, value)
        goal = min(limit, greatest + cfg.get("max_uncertainty", float("inf"))) + slack
        # Normalize, and include an arithmetic margin on every accepted leaf.
        bound, bary, chosen = _bound(x, candidates, b, goal / span - _EPS)
        if match is not None:
            used_angle = max(used_angle, float(match.angles(owners, chosen).max()))
            if used_angle > match.threshold:
                raise ValueError("surface cover violates normal match")
        bound = np.minimum(prior, (bound + _EPS) * span)
        if not np.isfinite(bound).all():
            raise ValueError("invalid surface distance bound")
        done = bound <= goal
        upper = max(upper, float(bound[done].max(initial=0.0)))
        active = np.flatnonzero(~done)
        kind, ratio = _plan(bary, depth, active)
        if trace is not None:
            trace.add(chosen, kind, ratio)
        if not len(active):
            return
        if depth >= cfg["max_depth"]:
            i = active[0]
            raise ValueError(
                f"unresolved surface distance: source face {owners[i]} upper {bound[i]:g} exceeds {goal:g}"
            )
        for idx, children in _partition(x, kind, ratio):
            parent = np.repeat(idx, children.shape[1])
            sub = children.reshape(-1, 3, 3)
            for k in range(0, len(parent), _BATCH):
                rows = parent[k : k + _BATCH]
                visit(sub[k : k + _BATCH], owners[rows], depth + 1, bound[rows])

    for k in range(0, len(source.f), _BATCH):
        root = a[source.f[k : k + _BATCH]]
        visit(root, np.arange(k, k + len(root)), 0, np.inf)
    upper = max(upper, witness["distance"])
    if "max_uncertainty" in cfg and upper - witness["distance"] > cfg["max_uncertainty"] + slack:
        raise ValueError("unresolved surface distance uncertainty")
    return dict(
        distance=sampled,
        **(
            {
                "normal_match": dict(
                    limit_deg=match.angle,
                    maximum_deg=used_angle,
                    rematched_samples=match.replaced,
                    search_nodes=match.visits,
                )
            }
            if match is not None
            else {}
        ),
        normal_angle_deg=angle,
        distance_upper_bound=upper,
        witness=witness,
        patches=count,
        deepest_subdivision=deepest,
        roundoff_allowance=slack,
    )
