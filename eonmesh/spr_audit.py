"""Export and independently check the geometry on both sides of a G-SPR stage."""

import numpy as np

from . import spr, spr_metric
from .quality import analyze
from .schema import load_json
from .tet_angles import dihedral_angles
from .tet_evidence import Evidence, _digest, _oriented, check_quality

BEFORE = "spr_before.vtu"
REPORT = "spr.json"


def validate(cfg):
    g = cfg["geometry"]
    if (
        g["type"] not in ("cad", "tet_mesh")
        or "surface_slip" in g
        or any(k in cfg for k in ("repair", "adapt", "meshopt", "centerline"))
    ):
        raise ValueError("spr requires CAD or tet_mesh without another adaptation stage")
    return spr.settings(cfg["spr"])


def _stats(values):
    return dict(
        min=float(values.min()),
        p05=float(np.percentile(values, 5)),
        mean=float(values.mean()),
        below_04=int((values < 0.4).sum()),
    )


def _summary(points, tets, regions, layer, a, metric):
    angles = dihedral_angles(points, tets)
    margin = np.minimum(angles.min(axis=1), 180.0 - angles.max(axis=1))
    groups = {"all": np.ones(len(tets), bool), "fluid": regions == 10, "solid": regions == 20}
    if layer is not None:
        groups.update(core=layer == 0, near_wall=layer > 0)
    data = {}
    for name, mask in groups.items():
        if mask.any():
            data[name] = dict(
                tetrahedra=int(mask.sum()),
                volume_m3=float(a.volumes[mask].sum()),
                mean_ratio=_stats(a.mean_ratio[mask]),
                metric_mean_ratio=_stats(metric[mask]),
                min_angle_deg=float(angles[mask].min()),
                max_angle_deg=float(angles[mask].max()),
                mean_margin_deg=float(margin[mask].mean()),
                margin_below_10=int((margin[mask] < 10).sum()),
            )
    return data


def _compare(before, after, regions, layer, p, metadata):
    x, t, a, m = before
    y, u, b, n = after
    skip, fixed = spr.locks(t, regions, a, layer, p, len(x))
    if (
        x.shape != y.shape
        or t.shape != u.shape
        or not np.array_equal(x[fixed], y[fixed])
        or not np.array_equal(t[skip], u[skip])
        or not np.array_equal(_oriented(a), _oriented(b))
        or not np.array_equal(a.neighbors >= 0, b.neighbors >= 0)
        or not np.array_equal(regions[a.owners], regions[b.owners])
    ):
        raise ValueError("SPR changed a protected surface, layer or region")
    old = _summary(x, t, regions, layer, a, m)
    new = _summary(y, u, regions, layer, b, n)
    for k, row in old.items():
        other = new[k]
        if (
            not np.isclose(row["volume_m3"], other["volume_m3"], rtol=1e-11, atol=0)
            or other["margin_below_10"] > row["margin_below_10"]
            or min(other["min_angle_deg"], 180 - other["max_angle_deg"]) + 1e-9
            < min(row["min_angle_deg"], 180 - row["max_angle_deg"])
        ):
            raise ValueError("SPR volume or angle guard failed")
        for name in ("mean_ratio", "metric_mean_ratio"):
            if (
                any(other[name][f] + 1e-11 < row[name][f] for f in ("min", "mean"))
                or other[name]["below_04"] > row[name]["below_04"]
            ):
                raise ValueError("SPR quality guard failed")
    return dict(
        settings=p,
        before=old,
        after=new,
        boundary_labels_sha256=metadata,
        locked_nodes=int(fixed.sum()),
        locked_cells=int(skip.sum()),
        interface_nodes=len(np.unique(a.faces[a.neighbors >= 0])),
        interface_triangles=int((a.neighbors >= 0).sum()),
        moved_nodes=int((x != y).any(axis=1).sum()),
        changed_cells=int((t != u).any(axis=1).sum()),
    )


def write(ctx: Evidence, points, cells, regions, a):
    from .bundle_io import _write_json

    cfg, layer = ctx.cfg, ctx.layer
    p = validate(cfg)
    field = spr_metric.tensors(points, a, p, ctx.scale)
    old = spr_metric.quality(points, cells, field)
    y, u, history = spr.improve(points, cells, regions, a, layer, field, p)
    b = analyze(y, u, regions, min_mean_ratio=cfg.get("quality", {}).get("min_mean_ratio", 0))
    new = spr_metric.quality(y, u, field)
    data = _compare(
        (points, cells, a, old), (y, u, b, new), regions, layer, p, _digest(ctx.tags, ctx.patches)
    )
    _write_json(ctx.directory / REPORT, dict(data, sweeps=history))
    ctx.save(BEFORE, points, cells, regions, a, old)
    return y, u, b, new, field


def _check_history(history, data, p):
    if not isinstance(history, list) or not 1 <= len(history) <= p["passes"]:
        raise ValueError("invalid SPR sweep count")
    fields = {
        "seeds",
        "searches",
        "states",
        "limited",
        "cavities",
        "replaced",
        "over_four",
        "moves",
    }
    for h in history:
        if (
            not isinstance(h, dict)
            or set(h) != fields
            or any(type(v) is not int or v < 0 for v in h.values())
            or not h["over_four"] <= h["cavities"] <= h["seeds"] <= p["max_seeds"]
            or not h["cavities"] <= h["searches"] <= h["seeds"] * (p["max_vertices"] - 5)
            or not h["limited"] * p["max_states"] <= h["states"] <= h["searches"] * p["max_states"]
            or not h["cavities"] * 4 + h["over_four"]
            <= h["replaced"]
            <= data["before"]["all"]["tetrahedra"]
            or (not p["smooth"] and h["moves"])
            or (not p["reconnect"] and h["seeds"])
        ):
            raise ValueError("invalid SPR search statistics")
    for k, f in (("changed_cells", "replaced"), ("moved_nodes", "moves")):
        bound = sum(h[f] for h in history)
        if data[k] > bound or (len(history) == 1 and data[k] != bound):
            raise ValueError("inconsistent SPR edit totals")


def verify(ctx: Evidence, volume, b):
    from .bundle_io import _consistent

    p = validate(ctx.cfg)
    layer = ctx.layer
    prior, a = ctx.load(BEFORE, volume, "SPR")
    x, t = prior.points, prior.cells[0].data
    y, u = volume.points, volume.cells[0].data
    regions = volume.cell_data["RegionID"][0]
    field = spr_metric.tensors(x, a, p, ctx.scale)
    old, new = spr_metric.quality(x, t, field), spr_metric.quality(y, u, field)
    check_quality(prior, "MetricMeanRatio", old, "SPR")
    check_quality(volume, "MetricMeanRatio", new, "SPR")
    expected = _compare(
        (x, t, a, old), (y, u, b, new), regions, layer, p, _digest(ctx.tags, ctx.patches)
    )
    data = load_json(ctx.directory / REPORT)
    if not isinstance(data, dict):
        raise ValueError("invalid SPR report")
    history = data.pop("sweeps", None)
    if not _consistent(data, expected):
        raise ValueError("inconsistent SPR report")
    _check_history(history, expected, p)
    return field, new
