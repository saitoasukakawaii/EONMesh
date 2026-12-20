"""Evidence for the optional last-stage CAD layer optimizer."""

import numpy as np

from . import cad_layers, interface_refine, layer_opt, spr_metric
from .layer_quality import _safe, _summary
from .quality import analyze
from .schema import load_json
from .tet_evidence import Evidence, _digest, _oriented, check_quality

BEFORE = "layer_before.vtu"
REPORT = "layer_opt.json"
ORDER = "column_order.json"


def _check(old, new, regions, layer, c, p, order, tags, patches):
    x, t, a, oldq = old
    y, u, b, newq = new
    if (
        order.shape != c.active.shape
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), c.active)
    ):
        raise ValueError("invalid layer column order")
    work = layer_opt.worklist(t, layer, a, c, p)
    fixed_order = np.setdiff1d(c.active, work) if p["reconnect"] else c.active
    if not np.array_equal(order[np.isin(order, fixed_order)], fixed_order):
        raise ValueError("protected column order changed")
    allowed = np.isin(c.roots, work) & (np.arange(len(x)) >= len(c.layout.zone))
    if not p["max_tilt_deg"]:
        allowed[:] = False
    locked = (layer <= 0) | ~np.isin(c.roots[t], work).any(axis=1)
    if (
        not p["reconnect"]
        and not np.array_equal(t, u)
        or not np.array_equal(t[locked], u[locked])
        or not np.array_equal(x[~allowed], y[~allowed])
        or not np.array_equal(_oriented(a), _oriented(b))
        or not np.array_equal(a.neighbors >= 0, b.neighbors >= 0)
        or not np.array_equal(regions[a.owners], regions[b.owners])
    ):
        raise ValueError("layer optimization changed a locked node, face or cell")
    # Preserve the root triangle and the advancing column in every cell
    # slot. The direct audit independently checks the ordered band templates.
    if not np.array_equal(
        np.sort(c.roots[t[layer > 0]], axis=1), np.sort(c.roots[u[layer > 0]], axis=1)
    ):
        raise ValueError("layer optimization changed an advancing column")
    active = c.active
    tips = c.layout.top[active]
    d = x[tips] - x[active]
    e = y[tips] - y[active]
    tilt = np.degrees(
        np.arctan2(np.linalg.norm(np.cross(d, e), axis=1), np.einsum("ij,ij->i", d, e))
    )
    if tilt.max() > p["max_tilt_deg"] + 1e-8:
        raise ValueError("layer column tilt exceeded limit")
    moved = (x != y).any(axis=1)
    return dict(
        settings=p,
        columns=len(active),
        candidate_columns=len(work),
        moved_columns=int(moved[tips].sum()),
        moved_nodes=int(moved.sum()),
        changed_tetrahedra=int((t != u).any(axis=1).sum()),
        max_tilt_deg=float(tilt.max()),
        max_relative_normal_height_loss=float(1 - np.cos(np.radians(tilt.max()))),
        max_tip_motion_m=float(np.linalg.norm(y[tips] - x[tips], axis=1).max()),
        boundary_labels_sha256=_digest(tags, patches),
        before=_summary(x, t, layer, a, oldq, c, p),
        after=_summary(y, u, layer, b, newq, c, p),
    )


def write(ctx: Evidence, x, t, r, a, metric, field, *, samples=None):
    from .bundle_io import _write_json

    cfg, scale, layer, tags, patches = ctx.cfg, ctx.scale, ctx.layer, ctx.tags, ctx.patches
    p = layer_opt.settings(cfg)
    _, plan = cad_layers.audit_layout(cfg["geometry"], scale, x, t, r, layer, a, tags, patches)
    c = layer_opt.columns(x, t, layer, a, plan, p)
    if field is None:
        field = np.broadcast_to(np.eye(3), (len(x), 3, 3))
    old = a.mean_ratio if metric is None else metric
    y, u, order, _ = layer_opt.improve(x, t, layer, a, field, c, p, regions=r)
    b = analyze(y, u, r)
    new = b.mean_ratio if metric is None else spr_metric.quality(y, u, field)
    report = _check((x, t, a, old), (y, u, b, new), r, layer, c, p, order, tags, patches)
    if not _safe(report["before"], report["after"]):
        # Decline the entire pass if local tradeoffs accumulate to a net loss.
        y, u, b, new, order = x, t, a, old, c.active
        report = _check((x, t, a, old), (x, t, a, old), r, layer, c, p, order, tags, patches)
    if b.mean_ratio.min() < cfg.get("quality", {}).get("min_mean_ratio", 0):
        raise ValueError("layer optimization below min_mean_ratio")
    ctx.save(BEFORE, x, t, r, a, metric)
    _write_json(ctx.directory / REPORT, report)
    if "interface" in p:
        _write_json(ctx.directory / interface_refine.ORDER, order.tolist())
        work = np.sort(layer_opt.worklist(t, layer, a, c, p))
        y, u, b, new, order = interface_refine.write(
            ctx, (y, u, b, new), r, field, c, work, p, order, samples
        )
    _write_json(ctx.directory / ORDER, order.tolist())
    return y, u, b, (new if metric is not None else None), order


def verify(ctx: Evidence, volume, b, prior, a, field, metric):
    from .bundle_io import _consistent

    cfg, scale, layer, tags, patches = ctx.cfg, ctx.scale, ctx.layer, ctx.tags, ctx.patches
    p = layer_opt.settings(cfg)
    if "interface" in p:
        final, analysis = volume, b
        volume, b = ctx.load(interface_refine.BEFORE, final, "interface optimization")
    x, t = prior.points, prior.cells[0].data
    y, u = volume.points, volume.cells[0].data
    r = volume.cell_data["RegionID"][0]
    _, plan = cad_layers.audit_layout(cfg["geometry"], scale, x, t, r, layer, a, tags, patches)
    c = layer_opt.columns(x, t, layer, a, plan, p)
    name = interface_refine.ORDER if "interface" in p else ORDER
    order = np.asarray(load_json(ctx.directory / name))
    old, new = a.mean_ratio, b.mean_ratio
    if "spr" in cfg:
        old, new = metric, spr_metric.quality(y, u, field)
        check_quality(volume, "MetricMeanRatio", new, "layer optimization")
    expected = _check((x, t, a, old), (y, u, b, new), r, layer, c, p, order, tags, patches)
    if not _safe(expected["before"], expected["after"]) or not _consistent(
        load_json(ctx.directory / REPORT), expected
    ):
        raise ValueError("inconsistent layer optimization report")
    if "interface" in p:
        work = np.sort(layer_opt.worklist(t, layer, a, c, p))
        return interface_refine.verify(
            ctx,
            (y, u, b, new),
            final,
            analysis,
            field,
            c,
            work,
            p,
            order,
            np.asarray(load_json(ctx.directory / ORDER)),
        )
    return order
