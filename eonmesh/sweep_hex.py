"""Four-curve Coons patches swept through corresponding cross sections."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle_io import _write_json
from .schema import WALL, keys, load_json, number


def patch(section):
    """Opposing edge samples run in the same parametric direction."""
    names = ("bottom", "top", "left", "right")
    keys(section, names)
    curves = []
    for name in names:
        edge = np.asarray(section[name])
        if (
            edge.ndim != 2
            or edge.shape[1] != 3
            or len(edge) < 2
            or edge.dtype.kind not in "iuf"
            or not np.isfinite(edge).all()
            or np.any(np.all(edge[1:] == edge[:-1], axis=1))
        ):
            raise ValueError("invalid section edge " + name)
        curves.append(edge.astype(float))
    b, t, left, r = curves
    if (
        len(b) != len(t)
        or len(left) != len(r)
        or not np.array_equal([b[0], b[-1], t[0], t[-1]], [left[0], r[0], left[-1], r[-1]])
    ):
        raise ValueError("opposite edge divisions or section corners disagree")
    u = np.linspace(0, 1, len(b))[None, :, None]
    v = np.linspace(0, 1, len(left))[:, None, None]
    correction = (1 - v) * ((1 - u) * b[0] + u * b[-1]) + v * ((1 - u) * t[0] + u * t[-1])
    grid = (1 - v) * b + v * t + (1 - u) * left[:, None] + u * r[:, None] - correction
    grid[0], grid[-1], grid[:, 0], grid[:, -1] = b, t, left, r
    return grid


def generate(cfg):
    keys(cfg, ("sections_mm", "divisions"), ("min_scaled_jacobian",))
    sections, divisions = cfg["sections_mm"], cfg["divisions"]
    if (
        not isinstance(sections, list)
        or len(sections) < 2
        or not isinstance(divisions, list)
        or len(divisions) != len(sections) - 1
        or any(type(n) is not int or n < 1 for n in divisions)
        or number(cfg.get("min_scaled_jacobian", 0.2), "min_scaled_jacobian") > 1
    ):
        raise ValueError("invalid sweep sections, divisions or quality threshold")
    first = sections[0]
    keys(first, ("bottom", "top", "left", "right"))
    if not isinstance(first["bottom"], list) or not isinstance(first["left"], list):
        raise ValueError("expected sampled section edges")
    nx, ny, nz = len(first["bottom"]), len(first["left"]), sum(divisions) + 1
    if min(nx, ny) < 2 or nx * ny * nz > 5_000_000:
        raise ValueError("sweep point budget exceeded")
    points = np.empty((nz, ny, nx, 3))
    points[0] = patch(first)
    start = 0
    for section, count in zip(sections[1:], divisions):
        if (
            not isinstance(section, dict)
            or not isinstance(section.get("bottom"), list)
            or not isinstance(section.get("left"), list)
            or len(section["bottom"]) != nx
            or len(section["left"]) != ny
        ):
            raise ValueError("incompatible section grids")
        end = patch(section)
        for j in range(1, count):
            points[start + j] = points[start] + (j / count) * (end - points[start])
        start += count
        points[start] = end
    stride = nx * ny
    base = np.arange(nx * ny * nz, dtype=np.int32).reshape(nz, ny, nx)[:-1, :-1, :-1]
    quad = np.array([0, 1, nx + 1, nx], dtype=np.int32)
    block = base[..., None] + np.r_[quad, quad + stride]
    faces = [
        block[0].reshape(-1, 8)[:, [0, 3, 2, 1]],
        block[-1].reshape(-1, 8)[:, [4, 5, 6, 7]],
    ]
    for strip, indices in (
        (block[:, 0], [0, 1, 5, 4]),
        (block[:, :, -1], [1, 2, 6, 5]),
        (block[:, -1], [2, 3, 7, 6]),
        (block[:, :, 0], [3, 0, 4, 7]),
    ):
        faces.append(strip.reshape(-1, 8)[:, indices])
    tags = np.concatenate(
        [
            np.full(len(rows), tag, dtype=np.int32)
            for rows, tag in zip(faces, (1, 2, WALL, WALL, WALL, WALL))
        ]
    )
    cells = block.reshape(-1, 8)
    return points.reshape(-1, 3), cells, np.zeros(len(cells), np.int32), np.vstack(faces), tags


def build(recipe, out):
    from . import centerline_hex as hx
    from .collision import check_intersections

    out = Path(out)
    if out.exists():
        raise ValueError("choose a new sweep directory")
    cfg = load_json(recipe)
    v, c, levels, f, m = generate(cfg)
    values = hx.native_check(v, c, levels, f, m, unlayered=True)
    report = hx.metrics(v, c, levels, f, m, values)
    if values[:, 0].min() < cfg.get("min_scaled_jacobian", 0.2):
        raise ValueError("swept block below corner scaled Jacobian threshold")
    check_intersections(*hx.skin(v, f), "sweep exterior")
    report.update(generator="sweep-hex", coordinate_unit="m", settings=cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "mesh"
        root.mkdir()
        hx.export(root, v, c, levels, f, m, values, [None, None])
        report["sha256"] = {path.name: hx.sha(path) for path in root.iterdir()}
        _write_json(root / "quality.json", report)
        hx.verify(root)
        root.rename(out)
    return report
