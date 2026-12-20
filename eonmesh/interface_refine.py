"""Constrained CAD interface stage. Only the builder needs OCC and the C++ kernel."""

import numpy as np

from . import cad_layers, interface_cad, spr_metric
from .bundle_io import _consistent, _write_json
from .layer_quality import _safe, _summary
from .quality import analyze
from .schema import load_json
from .tet_evidence import _digest, _oriented, check_quality

ORDER = "interface_order_before.json"
BEFORE = "interface_before.vtu"
REPORT = "interface.json"


def _layout(ctx, state, r, order):
    x, t, a, _ = state
    cad_layers.audit_layout(
        ctx.cfg["geometry"],
        ctx.scale,
        x,
        t,
        r,
        ctx.layer,
        a,
        ctx.tags,
        ctx.patches,
        column_order=order,
    )


def _compare(ctx, old, new, r, c, work, p, start, order, actions):
    x, t, a, oldq = old
    y, u, b, newq = new
    opt = p["interface"]
    limit = opt["max_slide"] * ctx.scale
    layer = ctx.layer
    allowed = np.isin(c.roots, work)
    locked = (layer <= 0) | ~allowed[t].any(axis=1)
    free = work if opt["joint"] or opt["weight_limit"] else []
    if (
        order.shape != start.shape
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), c.active)
        or not np.array_equal(order[~np.isin(order, free)], start[~np.isin(start, free)])
        or not len(free)
        and not np.array_equal(t, u)
        or not np.array_equal(t[locked], u[locked])
        or not np.array_equal(
            np.sort(c.roots[t[~locked]], axis=1), np.sort(c.roots[u[~locked]], axis=1)
        )
        or not np.array_equal(_oriented(a), _oriented(b))
        or not np.array_equal(a.neighbors >= 0, b.neighbors >= 0)
        or not np.array_equal(r[a.owners], r[b.owners])
    ):
        raise ValueError("invalid interface cavity or protected topology")
    delta = y - x
    dist = np.linalg.norm(delta, axis=1)
    moved = work[dist[work] > 0]
    inter = a.neighbors >= 0
    wall = a.faces[inter]
    entities = ctx.patches[0][inter]
    assigned = interface_cad.features(wall, entities, moved)
    n = len(c.layout.zone)
    pinned = interface_cad.pinned(
        x[:n] / ctx.scale, wall, entities, c.layout.profiles, opt["max_slide"]
    )
    if (
        not np.array_equal(x[~allowed], y[~allowed])
        or len(assigned) != len(moved)
        or pinned[moved].any()
        or np.any(dist[work] > limit * (1 + 1.0e-12))
        or not np.array_equal(x, y)
        and not limit
        or not np.allclose(
            delta[allowed], delta[c.roots[allowed]], atol=1.0e-11 * ctx.scale, rtol=0
        )
    ):
        raise ValueError("protected interface node or layer height changed")
    # Up to three coupled edge trials per wall face in the last sweep.
    edge_trials = 3 * len(wall) if limit and opt["joint"] else 0
    max_slides = opt["passes"] * len(work) * bool(limit) + 2 * edge_trials
    if (
        not isinstance(actions, dict)
        or set(actions) != {"slides", "cavities", "exudations", "weights"}
        or any(
            type(actions[k]) is not int or actions[k] < 0
            for k in ("slides", "cavities", "exudations")
        )
        or not isinstance(actions["weights"], dict)
        or not len(moved) <= actions["slides"] <= max_slides
        or actions["cavities"] > len(wall) * opt["passes"] * opt["joint"] + edge_trials
        or actions["exudations"] > len(work) * opt["passes"] * bool(opt["weight_limit"])
        or bool(actions["weights"]) != bool(actions["exudations"])
        or len(actions["weights"]) > actions["exudations"]
        or not (actions["exudations"] or actions["cavities"])
        and (np.any(order != start) or np.any(t != u))
    ):
        raise ValueError("invalid interface operation counts")
    for key, value in actions["weights"].items():
        if (
            not key.isdecimal()
            or int(key) >= len(x)
            or not allowed[int(key)]
            or type(value) not in (float, int)
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("invalid interface power weight")
    bad = (layer > 0) & (a.mean_ratio < p["target"])
    remaining = (layer > 0) & (b.mean_ratio < p["target"])
    if np.any((a.mean_ratio >= p["target"]) & (b.mean_ratio < p["target"])):
        raise ValueError("new sub-target interface cell")
    first = np.flatnonzero(c.station == 1)

    def height(points):
        return np.linalg.norm(points[first] - points[c.roots[first]], axis=1)

    return dict(
        settings=opt,
        recovered_slots=int(np.sum(bad & ~remaining)),
        new_below_target_slots=int(np.sum(remaining & ~bad)),
        max_first_height_change_m=float(np.max(np.abs(height(x) - height(y)))),
        relative_volume_change={
            str(int(k)): float(b.volumes[r == k].sum() / a.volumes[r == k].sum() - 1)
            for k in np.unique(r)
        },
        actions=actions,
        changed_cells=int(np.any(t != u, axis=1).sum()),
        moved_columns=len(moved),
        max_displacement_m=float(dist.max()),
        # The offline check compares these exact CAD samples to the output.
        samples=[dict(root=int(i), faces=assigned[i], point_m=y[i].tolist()) for i in moved],
        boundary_labels_sha256=_digest(ctx.tags, ctx.patches),
        before=_summary(x, t, layer, a, oldq, c, p, solid=True),
        after=_summary(y, u, layer, b, newq, c, p, solid=True),
    )


def _quality(ctx, x, t, a, field):
    if "spr" in ctx.cfg:
        return spr_metric.quality(x, t, field)
    return a.mean_ratio


def write(ctx, old, r, field, c, work, p, start, samples):
    from . import _native

    x, t, a, metric = old
    _layout(ctx, old, r, start)
    opt = p["interface"]
    limit = opt["max_slide"] * ctx.scale
    ids, targets = np.empty(0, dtype=np.int64), np.empty((0, 3))
    if limit:
        if samples is None:
            raise ValueError("missing CAD interface samples")
        ids, targets = samples.select(x, work)
    ctx.save(BEFORE, x, t, r, a, metric if "spr" in ctx.cfg else None)
    tensors = _native._tensors(x, field)
    # Retry a smaller subset of *actual* CAD samples, never a chord.
    # A final no-op is safer than losing patch membership or mean quality.
    for fraction in (1.0, 0.65, 0.0, None) if len(ids) else (0.0, None):
        if fraction is None:
            order = start
            new = old
            actions = dict(slides=0, cavities=0, exudations=0, weights={})
        else:
            keep = np.linalg.norm(targets - x[ids], axis=1) <= limit * fraction
            y, u, order, weights, slides, cavities, exudations = _native.kernel("refine_interface")(
                x,
                t,
                r,
                tensors,
                ctx.layer,
                c.roots,
                c.station,
                work,
                start,
                ids[keep],
                targets[keep],
                p["target"],
                limit,
                opt["weight_limit"],
                opt["passes"],
                opt["joint"],
            )
            if not np.array_equal(y[work], x[work]):
                # Every changed root must be a supplied point on its own entity.
                offered = {(int(i), *v) for i, v in zip(ids[keep], targets[keep])}
                if any((int(i), *y[i]) not in offered for i in work if np.any(y[i] != x[i])):
                    raise ValueError("unprojected CAD interface displacement")
            b = analyze(y, u, r)
            new = y, u, b, _quality(ctx, y, u, b, field)
            actions = dict(
                slides=slides,
                cavities=cavities,
                exudations=exudations,
                weights={str(i): float(weights[i]) for i in np.flatnonzero(weights)},
            )
            try:
                _layout(ctx, new, r, order)
            except ValueError:
                if not fraction:
                    raise
                continue
        report = _compare(ctx, old, new, r, c, work, p, start, order, actions)
        if _safe(report["before"], report["after"]):
            _write_json(ctx.directory / REPORT, report)
            return (*new, order)
    raise ValueError("interface optimization failed to preserve quality")


def verify(ctx, old, volume, b, field, c, work, p, start, order):
    x, t = volume.points, volume.cells[0].data
    r = volume.cell_data["RegionID"][0]
    q = _quality(ctx, x, t, b, field)
    if "spr" in ctx.cfg:
        check_quality(volume, "MetricMeanRatio", q, "interface optimization")
    new = x, t, b, q
    _layout(ctx, old, r, start)
    actual = load_json(ctx.directory / REPORT)
    if not isinstance(actual, dict):
        raise ValueError("invalid interface report")
    expected = _compare(ctx, old, new, r, c, work, p, start, order, actual.get("actions"))
    _layout(ctx, new, r, order)
    if (
        not _safe(expected["before"], expected["after"])
        or not _consistent(actual, expected)
        or actual["samples"] != expected["samples"]
    ):
        raise ValueError("inconsistent interface optimization report")
    return order
