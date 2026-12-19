"""Constrained Tet4 fill of two locked CAD shells via the optional C++ SDK."""

import numpy as np

from . import _native
from .quality import _metrics
from .schema import FLUID, SOLID, keys, number, vector


def settings(g):
    spec = g["native_delaunay"]
    keys(spec, (), ("radius_edge", "steiner_limit", "remesh"))
    if g.get("optimize_netgen") or g.get("refinement_balls"):
        raise ValueError("native_delaunay does not use Netgen or volume sizing balls")
    ratio = number(spec.get("radius_edge", 2.0), "radius_edge")
    limit = spec.get("steiner_limit", 1000000)
    if not 1 <= ratio <= 5 or type(limit) is not int or not 0 <= limit <= 10000000:
        raise ValueError("invalid native Delaunay controls")
    r = spec.get("remesh", {})
    keys(
        r, (), ("passes", "threshold", "regions", "center", "radius", "max_points", "relax_passes")
    )
    passes = r.get("passes", 4)
    threshold = number(r.get("threshold", 0.45), "remesh.threshold")
    regions = r.get("regions", [FLUID, SOLID])
    if (
        type(passes) is not int
        or not 0 <= passes <= 12
        or threshold > 1
        or not isinstance(regions, list)
        or not regions
        or any(type(v) is not int or v not in (FLUID, SOLID) for v in regions)
        or len(set(regions)) != len(regions)
    ):
        raise ValueError("invalid remesh controls")
    relax = r.get("relax_passes", 0)
    if type(relax) is not int or not 0 <= relax <= 8 or (relax and not passes):
        raise ValueError("invalid remesh.relax_passes or missing remesh passes")
    budget = r.get("max_points", 0)
    if type(budget) is not int or not 0 <= budget <= 10000 or (budget and not passes):
        raise ValueError("invalid remesh.max_points or missing remesh passes")
    if "center" in r or "radius" in r:
        vector(r.get("center"), "remesh.center")
        number(r.get("radius"), "remesh.radius")
    return ratio, limit, passes, threshold, regions, r


def _stats(x, t):
    q = _metrics(x, t)[1]
    return dict(
        count=len(t), minimum=float(q.min()), mean=float(q.mean()), below_02=int((q < 0.2).sum())
    )


def fill(points, core, solid, options, common, g, report):
    ratio, limit, passes, threshold, regions, r = settings(g)
    max_volume = options["Mesh.MeshSizeMax"] ** 3 / 6
    add = [points]
    cells = []
    domains = []
    rows = []
    offset = len(points)
    for region, tri in ((FLUID, core), (SOLID, solid)):
        # Use one shared global ID for each prescribed point, including
        # transitions between uncovered wall triangles and layer tips.
        ids, f = np.unique(np.vstack([tri, common]), return_inverse=True)
        x, t = _native.kernel("delaunay")(
            points[ids], f.reshape(-1, 3), region, ratio, max_volume, limit
        )
        before = _stats(x, t)
        down = same = up = inserted = delta = 0
        if passes and region in regions:
            locked = np.zeros(len(t), np.int8)
            if "center" in r:
                outside = np.linalg.norm(x - np.asarray(r["center"]), axis=1) > r["radius"]
                locked = outside[t].any(axis=1).astype(np.int8)
            t, _, down, same, up, x, inserted, delta = _native.kernel("remesh")(
                x,
                t,
                np.full(len(t), region),
                locked,
                region,
                passes,
                threshold,
                r.get("max_points", 0),
                r.get("relax_passes", 0),
            )
        rows.append(
            dict(
                region=region,
                before=before,
                after=_stats(x, t),
                flips_32=down,
                flips_44=same,
                expansions=up,
                inserted=inserted,
                cone_delta=delta,
            )
        )
        extra = x[len(ids) :]
        index = np.r_[ids, np.arange(offset, offset + len(extra), dtype=np.int64)]
        cells.append(index[t])
        add.append(extra)
        domains.append(np.full(len(t), region, dtype=np.int64))
        offset += len(extra)
    report["native_delaunay"] = rows
    return np.vstack(add), np.vstack(cells), np.concatenate(domains)


def verify(report, g, regions, layer):
    _, _, passes, _, selected, spec = settings(g)
    rows = report.get("native_delaunay")
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("missing native Delaunay evidence")
    for region, row in zip((FLUID, SOLID), rows):
        counts = [row[k] for k in ("flips_32", "flips_44", "expansions", "inserted")]
        mask = regions == region
        if layer is not None:
            mask &= layer <= 0
        a, b = row["before"], row["after"]
        if (
            row["region"] != region
            or any(type(c) is not int or c < 0 for c in counts)
            or (any(counts) and (not passes or region not in selected))
            or counts[3] > spec.get("max_points", 0)
            or type(row["cone_delta"]) is not int
            or (not counts[3] and row["cone_delta"])
            or a["count"] - counts[0] + counts[2] + row["cone_delta"] != b["count"]
            or b["count"] != int(mask.sum())
            or b["minimum"] + 1e-12 < a["minimum"]
            or any(
                not (
                    0 < s["minimum"] <= s["mean"] + 1e-12
                    and s["mean"] <= 1 + 1e-12
                    and 0 <= s["below_02"] <= s["count"]
                )
                for s in (a, b)
            )
        ):
            raise ValueError("inconsistent native Delaunay evidence")
