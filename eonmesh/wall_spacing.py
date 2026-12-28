"""Wall-normal resolution of oriented Wedge6 and Hex8 stacks (millimetres)."""

import numpy as np

from .schema import keys, number


def settings(cfg):
    keys(
        cfg,
        (),
        (
            "min_first_fraction",
            "max_first_fraction",
            "max_angle_deg",
            "max_growth_error",
            "min_coverage",
        ),
    )
    out = {k: number(v, k, positive=False) for k, v in cfg.items()}
    if (
        any(v < 0 for v in out.values())
        or out.get("min_coverage", 1) > 1
        or out.get("max_angle_deg", 90) > 90
        or out.get("min_first_fraction", 0) > out.get("max_first_fraction", np.inf)
    ):
        raise ValueError("invalid wall spacing limits")
    return out


def _stats(x):
    return dict(
        zip(("min", "p05", "median", "p95", "max"), np.percentile(x, [0, 5, 50, 95, 100]).tolist())
    )


def audit(points_mm, wall, cells, layers, first_mm, growth, limits, *, levels=None):
    """Trace each oriented wall corner inward. All projections use its original normal.

    first_mm may be a scalar or an array indexed by global point ID. The same
    vertex can have different incident normals. Never average those at a crease.
    """
    cfg = settings(limits)
    p, face, c = map(np.asarray, (points_mm, wall, cells))
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or p.dtype.kind not in "iuf"
        or not np.isfinite(p).all()
        or face.ndim != 2
        or face.shape[1] not in (3, 4)
        or not len(face)
        or c.ndim != 2
        or c.shape[1] != 2 * face.shape[1]
        or type(layers) is not int
        or not 1 <= layers <= 1000
        or len(c) != layers * len(face)
        or any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= len(p) for a in (face, c))
    ):
        raise ValueError("invalid layer cells, count or coordinates")
    growth = number(growth, "growth")
    p = p.astype(float, copy=False)
    n = face.shape[1]
    first = np.asarray(first_mm)
    if first.ndim:
        if first.shape != (len(p),) or first.dtype.kind not in "iuf":
            raise ValueError("expected one first height per point")
        first = first[face]
        if not np.isfinite(first).all() or np.any(first <= 0):
            raise ValueError("invalid first height")
    else:
        first = number(first_mm, "first_mm")
    if levels is not None:
        levels = np.asarray(levels)
        if levels.shape != (len(c),) or levels.dtype.kind not in "iu":
            raise ValueError("invalid layer IDs")
    x = p[face]
    normal = np.cross(np.roll(x, -1, axis=1) - x, np.roll(x, 1, axis=1) - x)
    size = np.linalg.norm(normal, axis=2)
    if np.any(size <= 0):
        raise ValueError("degenerate wall corner")
    normal /= size[..., None]

    # Associate by oriented face, independent of volume and wall row order.
    def canonical(a):
        start = a.argmin(axis=1)
        return np.take_along_axis(a, (start[:, None] + np.arange(n)) % n, axis=1)

    def order(a):
        return np.lexsort(a.T[::-1])

    outer, inner = c[:, n:], c[:, :n]
    inward = np.full(len(p), -1, dtype=np.intp)
    inward[outer] = inner
    if (
        np.any(inward[outer] != inner)
        or len(np.unique(inward[inward >= 0])) != np.count_nonzero(inward >= 0)
        or np.intersect1d(face, inner).size
    ):
        raise ValueError("branched, cyclic or merged layer column")
    # Group once instead of rescanning the whole stack at each depth.
    depth = np.zeros(len(p), dtype=np.int32)
    ring = np.unique(face)
    for k in range(1, layers + 1):
        depth[ring] = k
        ring = inward[ring]
        if np.any(ring < 0):
            raise ValueError("broken layer column")
    distance = depth[outer[:, 0]]
    if not np.all(np.bincount(distance, minlength=layers + 1)[1:] == len(face)):
        raise ValueError("incomplete layer face coverage")
    grouped = np.argsort(distance, kind="stable").reshape(layers, len(face))
    current = face
    total = np.zeros_like(size)
    worst = np.zeros(len(face))
    error = np.zeros(len(face))
    rows = []
    previous = None
    for k in range(1, layers + 1):
        ids = grouped[k - 1]
        a, b = canonical(current), canonical(outer[ids])
        sorted_faces = a[order(a)]
        if (
            not np.array_equal(sorted_faces, b[order(b)])
            or np.any(np.all(sorted_faces[1:] == sorted_faces[:-1], axis=1))
            or (levels is not None and np.any(levels[ids] != k))
        ):
            raise ValueError("incomplete or mismatched layer faces")
        nxt = inward[current]
        if np.any(nxt < 0):
            raise ValueError("broken layer column")
        d = p[current] - p[nxt]
        height = np.einsum("ijk,ijk->ij", normal, d)
        if np.any(height <= 0) or not np.isfinite(height).all():
            raise ValueError("nonpositive projected wall height")
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(normal, d), axis=2), height))
        worst = np.maximum(worst, angle.max(axis=1))
        total += height
        row = dict(layer=k, normal_height_mm=_stats(height), angle_deg=_stats(angle))
        if previous is None:
            fraction = height / first
            minimum, maximum = fraction.min(axis=1), fraction.max(axis=1)
            row["fraction_of_design"] = _stats(fraction)
        else:
            ratio = height / previous
            error = np.maximum(error, np.abs(ratio / growth - 1).max(axis=1))
            row["growth"] = _stats(ratio)
        previous = height
        rows.append(row)
        current = nxt
    return _finish(cfg, face, size, rows, minimum, maximum, worst, error, total)


def _finish(cfg, face, size, rows, minimum, maximum, worst, error, total):
    n = face.shape[1]
    tol = 1.0e-10
    ok = (
        (minimum >= cfg.get("min_first_fraction", 0) - tol)
        & (maximum <= cfg.get("max_first_fraction", np.inf) + tol)
        & (worst <= cfg.get("max_angle_deg", 90) + tol)
        & (error <= cfg.get("max_growth_error", np.inf) + tol)
    )
    coverage = float(ok.mean())
    # Split Quad4 on the same (0,2) diagonal used by the exterior audit.
    area = size[:, 1] / 2
    if n == 4:
        area += size[:, 3] / 2
    if coverage + tol < cfg.get("min_coverage", 1):
        raise ValueError(
            f"wall spacing coverage {coverage:.6g} below limit, "
            f"first failing wall face {np.flatnonzero(~ok)[0]}"
        )
    fields = dict(
        MinFirstHeightFraction=minimum,
        MaxFirstHeightFraction=maximum,
        MaxColumnAngle_deg=worst,
        MaxRelativeGrowthError=error,
        MinNormalThickness_mm=total.min(axis=1),
        SpacingPass=ok.astype(np.int32),
    )
    report = dict(
        limits=cfg,
        wall_faces=len(face),
        passing_faces=int(ok.sum()),
        face_coverage=coverage,
        area_coverage=float(area[ok].sum() / area.sum()),
        layers=rows,
        normal_thickness_mm=_stats(total),
        max_relative_growth_error=float(error.max()),
        worst_angle_wall_face=int(worst.argmax()),
        thinnest_relative_first_wall_face=int(minimum.argmin()),
    )
    return report, fields


def audit_front(points_mm, wall, layer, scale, growth, limits):
    """Measure every wall corner of a replayed variable-count triangular stack.

    A shared vertex can have two independent directions on a concave crease.
    Transition elements retain the original corner paths. Do not invent
    zero-height samples beyond the last active layer.
    """
    cfg = settings(limits)
    faces = layer.rings[0][layer.columns]
    index = {tuple(sorted(f)): i for i, f in enumerate(faces.tolist())}
    try:
        order = np.array([index[tuple(sorted(f))] for f in wall.tolist()])
    except KeyError as exc:
        raise ValueError("adaptive wall ID mismatch") from exc
    if len(order) != len(faces) or len(np.unique(order)) != len(faces):
        raise ValueError("adaptive wall coverage mismatch")
    face = faces[order]
    a, b, c = points_mm[face.T]
    normal = np.cross(b - a, c - a)
    area2 = np.linalg.norm(normal, axis=1)
    normal /= area2[:, None]
    count = layer.heights[order]
    total = np.zeros_like(count, dtype=float)
    worst = np.zeros(len(face))
    error = np.zeros(len(face))
    current = face
    rows = []
    cols = layer.columns[order]
    previous = None
    for k in range(1, len(layer.rings)):
        active = count >= k
        if not active.any():
            break
        nxt = layer.rings[k][cols]
        d = points_mm[current] - points_mm[nxt]
        height = np.einsum("ik,ijk->ij", normal, d)
        if (
            not np.isfinite(height).all()
            or np.any(height[active] <= 0)
            or np.any(height[~active] != 0)
        ):
            raise ValueError("invalid adaptive layer height")
        angle = np.degrees(
            np.arctan2(np.linalg.norm(np.cross(normal[:, None, :], d), axis=2), height)
        )
        worst = np.maximum(worst, angle.max(axis=1))
        total += height
        row = dict(
            layer=k,
            active_corners=int(active.sum()),
            full_faces=int(active.all(axis=1).sum()),
            normal_height_mm=_stats(height[active]),
            angle_deg=_stats(angle[active]),
        )
        if k == 1:
            fraction = height / (layer.first[order] * scale * 1000)
            minimum, maximum = fraction.min(axis=1), fraction.max(axis=1)
            row["fraction_of_design"] = _stats(fraction)
        else:
            ratio = height[active] / previous[active]
            np.maximum.at(error, np.nonzero(active)[0], np.abs(ratio / growth - 1))
            row["growth"] = _stats(ratio)
        rows.append(row)
        previous = height
        current = nxt
    result, fields = _finish(
        cfg, face, np.repeat(area2[:, None], 3, axis=1), rows, minimum, maximum, worst, error, total
    )
    fields.update(MinLayerCount=count.min(axis=1), MaxLayerCount=count.max(axis=1))
    return result, fields
