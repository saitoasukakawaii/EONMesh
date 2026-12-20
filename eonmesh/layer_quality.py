"""Measure all incident domains against the frozen metric used to optimize the layers."""

import numpy as np

from . import layer_opt
from .tet_angles import angle_margin


def _stats(values):
    return dict(
        min=float(values.min()), p05=float(np.percentile(values, 5)), mean=float(values.mean())
    )


def _summary(x, t, layer, a, metric, c, p, *, solid=False):
    data = {"tangential_triangles": _stats(layer_opt._tri_quality(x[c.shells][None])[0])}
    masks = {"near_wall": layer > 0, "core": layer == 0}
    if solid:
        masks["solid"] = layer < 0
    for k in range(1, len(c.layout.profiles) + 1):
        masks[f"patch_{k}"] = (layer > 0) & (c.layout.zone[c.slot] == k)
    for name, mask in masks.items():
        margin = angle_margin(x, t[mask])
        q = a.mean_ratio[mask]
        data[name] = dict(
            tetrahedra=int(mask.sum()),
            mean_ratio=_stats(q),
            metric_mean_ratio=_stats(metric[mask]),
            angle_margin_deg=_stats(margin),
            below_target=int((q < p["target"]).sum()),
            below_5_deg=int((margin < 5).sum()),
            below_10_deg=int((margin < 10).sum()),
        )
    return data


def _safe(before, after):
    for name in ("near_wall", "core", "solid"):
        if name not in before:
            continue
        a, b = before[name], after[name]
        if any(a[k] < b[k] for k in ("below_target", "below_5_deg", "below_10_deg")):
            return False
        if a["angle_margin_deg"]["min"] > b["angle_margin_deg"]["min"] + 1e-9:
            return False
        for q in ("mean_ratio", "metric_mean_ratio"):
            if any(a[q][k] > b[q][k] + 1e-11 for k in ("min", "mean")):
                return False
    return all(
        before["tangential_triangles"][k] <= after["tangential_triangles"][k] + 1e-11
        for k in ("min", "mean")
    )
