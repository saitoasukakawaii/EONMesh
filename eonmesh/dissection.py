"""Idealized dissected cylinder. All five anatomical parts share a single mesh."""

import math

import numpy as np

from .config import EXTERIOR, FLUID, SOLID, keys, number

TRUE, FALSE, FLAP, WALL, TEAR = 1, 2, 3, 4, 5


def _count(length, spacing):
    ratio = length / spacing
    if not math.isfinite(ratio) or ratio > np.iinfo(np.intp).max // 32:
        raise ValueError("dissection subdivision count exceeds array limits")
    return max(1, math.ceil(ratio))


def _tears(items, start, end, span):
    if not isinstance(items, list) or not items:
        raise ValueError("tears must contain at least one opening")
    result = []
    for item in items:
        keys(item, ("x_start", "x_end", "width"), ("z_center",))
        a = number(item["x_start"], "x_start")
        b = number(item["x_end"], "x_end")
        half = number(item["width"], "width") / 2
        z = number(item.get("z_center", 0), "z_center", positive=False)
        if not start < a < b < end:
            raise ValueError(
                "tears must be ordered, separated and strictly inside the uncapped span"
            )
        if not -span < z - half < z + half < span:
            raise ValueError("tear must leave intact flap at both wall attachments")
        result.append((a, b, z - half, z + half))
        start = b
    return result


def _subdivide(lines, h):
    """Insert the same number of intervals between corresponding anchors on every row."""
    pieces = []
    for left, right in zip(lines.T[:-1], lines.T[1:]):
        count = _count(np.max(right - left), h)
        pieces.append(np.linspace(left, right, count, endpoint=False, axis=-1))
    grid = np.column_stack((*pieces, lines[:, -1]))
    if np.any(np.diff(grid, axis=1) <= 0):
        raise ValueError("collapsed dissection subdivision")
    return grid


def _quads(a, b, c, d):
    return np.stack((a, b, d, a, d, c), axis=-1).reshape(-1, 3)


def _lumen(points, row, side, radius, h):
    """Triangulate a convex circular segment, retaining every point on its chord."""
    try:
        from scipy.spatial import Delaunay, QhullError
    except ImportError as exc:
        raise RuntimeError("dissection requires eonmesh[dissection]") from exc

    y = points[row[0]][0]
    angle = math.acos(side * y / radius)
    n = 2 * max(2, _count(radius * angle, h))
    angles = np.linspace(-angle, angle, n + 1)[1:-1]
    offset = len(points)
    points.extend(side * radius * np.column_stack((np.cos(angles), np.sin(angles))))
    arc = np.arange(offset, len(points))
    # Chord samples belong to the flap too. Insert only interior lattice points
    # strictly inside the apothem of this arc to preserve the polygonal boundary.
    r_inner = radius * math.cos(angle / n) - 0.4 * h
    dy = h * math.sqrt(3) / 2
    for i in range(1, _count(radius - side * y, dy)):
        level = y + side * i * dy
        if abs(level) < r_inner:
            zmax = math.sqrt((r_inner - level) * (r_inner + level))
            steps = _count(zmax, h)
            z = (np.arange(-steps, steps + 1) + 0.5 * (i % 2)) * h
            points.extend((level, value) for value in z[np.abs(z) < zmax])
    ids = np.r_[row, offset : len(points)]
    coords = np.array([points[j] for j in ids]) / radius
    try:
        mesh = Delaunay(coords)
    except QhullError as exc:
        raise ValueError("cannot triangulate lumen, check flap offsets and sizes") from exc
    rim = np.r_[row[::-side], arc]
    expected = {tuple(sorted(e)) for e in zip(rim, np.roll(rim, -1))}
    hull = {tuple(e) for e in np.sort(ids[mesh.convex_hull], axis=1)}
    if hull != expected or len(mesh.coplanar):
        raise ValueError("lumen triangulation lost a section vertex or chord edge")
    return ids[mesh.simplices], arc


def _section(radius, wall, lower, upper, nf, nw, tears, h):
    # Straight cuts across the flap at every z edge give exact rectangular openings.
    y = np.linspace(lower, upper, nf + 1)
    span = np.sqrt((radius - y) * (radius + y))
    cuts = sorted({z for tear in tears for z in tear[2:]})
    anchors = np.column_stack((-span, np.tile(cuts, (len(y), 1)), span))
    z = _subdivide(anchors, h)
    grid = np.arange(z.size).reshape(z.shape)
    points = list(np.column_stack((np.repeat(y, z.shape[1]), z.ravel())))
    flap = _quads(grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:])
    tl, low_arc = _lumen(points, grid[0], -1, radius, h)
    fl, high_arc = _lumen(points, grid[-1], 1, radius, h)
    rim = np.r_[low_arc, grid[:, 0], high_arc, grid[::-1, -1]]
    inner = np.asarray(points)[rim]
    rings = [rim]
    for i in range(1, nw + 1):
        rings.append(len(points) + np.arange(len(rim)))
        points.extend(inner * (1 + wall / radius * (i / nw)))
    rings = np.asarray(rings)
    following = np.roll(rings, -1, axis=1)
    outer = _quads(rings[:-1], following[:-1], rings[1:], following[1:])
    triangles = np.vstack((tl, fl, flap, outer))
    labels = np.repeat([TRUE, FALSE, FLAP, WALL], [len(tl), len(fl), len(flap), len(outer)])
    return np.asarray(points), triangles, labels, rings[-1], z[0]


def _extrude(yz, triangles, stations, scale):
    # Sort the lower triangle first. The diagonal of every vertical quadrilateral
    # goes from the lesser bottom ID to the greater top ID, on both incident prisms.
    width = len(yz)
    a, b, c = np.sort(triangles, axis=1).T
    u, v = yz[b] - yz[a], yz[c] - yz[a]
    area2 = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    if not np.isfinite(area2).all() or np.any(area2 == 0):
        raise ValueError("degenerate dissection cross section")
    A, B, C = a + width, b + width, c + width
    prism = np.column_stack((a, b, c, C, a, B, b, C, a, A, B, C)).reshape(-1, 3, 4)
    prism[area2 < 0] = prism[area2 < 0][:, :, [1, 0, 2, 3]]
    offsets = width * np.arange(len(stations) - 1)
    cells = (offsets[:, None, None] + prism.reshape(-1, 4)).reshape(-1, 4)
    points = np.empty((len(stations), width, 3))
    points[:, :, 0] = stations[:, None] * scale
    points[:, :, 1:] = yz * scale
    if not np.isfinite(points).all() or np.any(np.diff(points[:, 0, 0]) <= 0):
        raise ValueError("unrepresentable dissection dimensions")
    return points.reshape(-1, 3), cells


def _boundary(triangles, anatomy, rim, width):
    result = {}
    shift = len(anatomy) * width
    for face, first, last in zip(np.sort(triangles, axis=1).tolist(), anatomy[0], anatomy[-1]):
        result[tuple(face)] = 1 if first == TRUE else 11
        result[tuple(i + shift for i in face)] = {TRUE: 2, FALSE: 100}.get(last, 12)
    for u, v in zip(rim.tolist(), np.roll(rim, -1).tolist()):
        a, b = sorted((u, v))
        for _ in range(len(anatomy)):
            result[a, b, b + width] = EXTERIOR
            result[a, a + width, b + width] = EXTERIOR
            a, b = a + width, b + width
    return result


def generate(config: dict, scale: float):
    """Return coordinates in metres, positive Tet4, regions, exterior tags and anatomy IDs."""
    keys(
        config,
        (
            "type",
            "length",
            "radius",
            "wall_thickness",
            "flap_thickness",
            "proximal_cap",
            "axial_size",
            "cross_section_size",
            "tears",
        ),
        ("flap_offset", "distal_cap", "flap_layers", "wall_layers"),
    )
    if config["type"] != "dissection":
        raise ValueError("expected dissection geometry")
    scale = number(scale, "scale")
    length = number(config["length"], "length")
    radius = number(config["radius"], "radius")
    wall = number(config["wall_thickness"], "wall_thickness")
    half = number(config["flap_thickness"], "flap_thickness") / 2
    offset = number(config.get("flap_offset", 0), "flap_offset", positive=False)
    lower, upper = offset - half, offset + half
    if not -radius < lower < upper < radius or not radius < radius + wall < math.inf:
        raise ValueError("flap must lie inside the lumen and wall must increase the radius")
    start = number(config["proximal_cap"], "proximal_cap")
    distal = number(config.get("distal_cap", 0), "distal_cap", positive=False)
    end = length - distal
    if not (0 < start < end <= length) or distal < 0 or (distal > 0 and end == length):
        raise ValueError("invalid false-lumen cap lengths")
    dx = number(config["axial_size"], "axial_size")
    h = number(config["cross_section_size"], "cross_section_size")
    nf, nw = config.get("flap_layers", 1), config.get("wall_layers", 1)
    if any(type(n) is not int or n < 1 for n in (nf, nw)):
        raise ValueError("flap_layers and wall_layers must be positive integers")
    reach = max(abs(lower), abs(upper))
    span = math.sqrt((radius - reach) * (radius + reach))
    tears = _tears(config["tears"], start, end, span)
    anchors = sorted({0, start, end, length, *(x for tear in tears for x in tear[:2])})
    stations = _subdivide(np.array([anchors]), dx)[0]
    yz, triangles, labels, rim, z = _section(radius, wall, lower, upper, nf, nw, tears, h)
    anatomy = np.tile(labels, (len(stations) - 1, 1))
    caps = (stations[1:] <= start) | (stations[:-1] >= end)
    anatomy[np.ix_(caps, labels == FALSE)] = WALL
    flap = np.flatnonzero(labels == FLAP)
    for a, b, left, right in tears:
        rows = (stations[:-1] >= a) & (stations[1:] <= b)
        columns = (z[:-1] >= left) & (z[1:] <= right)
        through = np.tile(np.repeat(columns, 2), nf)
        anatomy[np.ix_(rows, flap[through])] = TEAR
    boundary = _boundary(triangles, anatomy, rim, len(yz))
    points, cells = _extrude(yz, triangles, stations, scale)
    ids = np.repeat(anatomy.ravel(), 3)
    regions = np.where((ids == WALL) | (ids == FLAP), SOLID, FLUID)
    return points, cells, regions, boundary, ids
