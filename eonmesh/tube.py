"""Conforming piecewise-conical tubes aligned with the positive x axis."""

from __future__ import annotations

import math

import numpy as np

from .schema import EXTERIOR, FLUID, SOLID, WALL, keys, number


def _count(value, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _profiles(stations: list) -> np.ndarray:
    if not isinstance(stations, list) or len(stations) < 2:
        raise ValueError("tube.stations requires at least two stations")
    profiles = []
    for i, station in enumerate(stations):
        name = f"tube.stations[{i}]"
        keys(station, ("x", "radius"), ("thickness",))
        if i and ("thickness" in station) != ("thickness" in stations[0]):
            raise ValueError("Specify thickness at all stations for FSI or none for CFD")
        x = number(station["x"], f"{name}.x", positive=False)
        r = number(station["radius"], f"{name}.radius")
        t = number(station["thickness"], f"{name}.thickness") if "thickness" in station else 0.0
        if i and x <= profiles[-1][0]:
            raise ValueError("tube station x values must be strictly increasing")
        profiles.append((x, r, t))
    return np.array(profiles)


def _cross_section(sectors: int, layers: int):
    """Use the same edge direction in both prisms adjoining any shared edge."""
    rings = 1 + np.arange(layers * sectors, dtype=np.int64).reshape(layers, sectors)
    following = np.roll(rings, -1, axis=1)
    fan = np.column_stack((np.zeros(sectors, dtype=np.int64), rings[0], following[0]))
    a, b = rings[:-1], following[:-1]
    c, d = rings[1:], following[1:]
    # Every ring edge follows increasing angle, including across the seam.
    # All other edges point outwards, even at the fluid/solid interface.
    strips = np.stack((a, b, d, a, c, d), axis=-1).reshape(-1, 3)
    triangles = np.vstack((fan, strips))
    return triangles, rings[-1], following[-1]


def _extrude(triangles, sectors, width, steps):
    """Split each prism along the prescribed side diagonals into three Tet4."""
    a, b, c = triangles.T
    top_a, top_b, top_c = triangles.T + width
    cells = np.stack((a, b, c, top_c, a, top_b, b, top_c, a, top_a, top_b, top_c), axis=-1).reshape(
        -1, 3, 4
    )
    # The (a, b, d) triangles in each annular strip are clockwise.
    clockwise = cells[sectors::2]
    clockwise[:, :, [0, 1]] = clockwise[:, :, [1, 0]]
    offsets = np.arange(steps, dtype=np.int64) * width
    return (offsets[:, None, None] + cells.reshape(-1, 4)).reshape(-1, 4)


def generate(config: dict, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return SI coordinates, oriented cells, regions and exterior face tags.

    Axial intervals are subdivided separately, preserving every specified
    station. The radial fluid width grows geometrically from the wall towards
    the axis. Solid layers are equally spaced at each cross section.
    """
    if "algorithm" in config:
        from . import direct

        return direct.generate(config, scale)[:4]
    keys(
        config,
        ("type", "stations", "sectors", "radial_layers", "axial_size"),
        ("growth", "wall_layers", "wall_band"),
    )
    if config["type"] != "tube":
        raise ValueError("Expected a geometry of type 'tube'")
    sectors = _count(config["sectors"], "tube.sectors", 3)
    radial = _count(config["radial_layers"], "tube.radial_layers")
    growth = number(config.get("growth", 1), "tube.growth")
    size = number(config["axial_size"], "tube.axial_size")
    scale = number(scale, "scale")
    if growth < 1:
        raise ValueError("tube.growth must be >= 1")
    profiles = _profiles(config["stations"])
    wall = 0
    if profiles[0, 2] > 0:
        wall = _count(config.get("wall_layers", 1), "tube.wall_layers")
    elif "wall_layers" in config:
        raise ValueError("wall_layers requires a positive thickness at all stations")

    band = config.get("wall_band")
    if "wall_band" in config:
        keys(band, ("fraction", "layers"), ("growth",))
        depth = number(band["fraction"], "wall_band.fraction")
        count = _count(band["layers"], "wall_band.layers")
        if depth >= 1 or count >= radial:
            raise ValueError("wall_band must leave a nonempty core")
    width = 1 + sectors * (radial + wall)
    with np.errstate(over="ignore", under="ignore"):
        ratios = np.diff(profiles[:, 0]) / size
        if not np.all(np.isfinite(ratios)):
            raise ValueError("Unrepresentable axial subdivision count")
        counts = [max(1, math.ceil(ratio)) for ratio in ratios]
        steps = sum(counts)
        cell_count = 3 * steps * sectors * (2 * (radial + wall) - 1)
        if cell_count > np.iinfo(np.intp).max // 32:
            raise ValueError("Requested tube connectivity exceeds array size limits")

        sections = [
            np.linspace(start, end, n, endpoint=False)
            for start, end, n in zip(profiles[:-1], profiles[1:], counts)
        ]
        x, radius, thickness = (np.vstack([*sections, profiles[-1]]) * scale).T
        core = radial if band is None else radial - count
        fractions = np.cumsum(growth ** -np.arange(core, dtype=float))
        fractions /= fractions[-1]
        if band is not None:
            from .layers import fractions as spacing

            steps_inward = spacing(count, band.get("growth", 1))
            fractions = np.r_[fractions * (1 - depth), 1 - depth * steps_inward[-2::-1]]
        distances = radius[:, None] * fractions
        if wall:
            outer = radius[:, None] + thickness[:, None] * (np.arange(1, wall + 1) / wall)
            distances = np.column_stack((distances, outer))
    if (
        not np.isfinite(x).all()
        or not np.isfinite(distances).all()
        or np.any(np.diff(x) <= 0)
        or np.any(np.diff(distances, axis=1, prepend=0) <= 0)
    ):
        raise ValueError("Tube dimensions, scale or growth produced collapsed or nonfinite layers")

    theta = np.arange(sectors) * (2 * np.pi / sectors)
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    points = np.empty((steps + 1, width, 3))
    points[:, :, 0] = x[:, None]
    points[:, 0, 1:] = 0
    points[:, 1:, 1:] = (distances[:, :, None, None] * directions).reshape(steps + 1, -1, 2)

    triangles, rim, following = _cross_section(sectors, radial + wall)
    n_fluid = sectors * (2 * radial - 1)
    cells = _extrude(triangles, sectors, width, steps)
    regions = np.full((steps, len(triangles), 3), SOLID, dtype=np.int64)
    regions[:, :n_fluid] = FLUID

    boundary = {}
    for i, tri in enumerate(triangles.tolist()):
        face = tuple(sorted(tri))
        boundary[face] = 1 if i < n_fluid else 11
        boundary[tuple(p + steps * width for p in face)] = 2 if i < n_fluid else 12
    side_tag = EXTERIOR if wall else WALL
    for offset in range(0, steps * width, width):
        for a, b in zip((rim + offset).tolist(), (following + offset).tolist()):
            boundary[tuple(sorted((a, b, b + width)))] = side_tag
            boundary[tuple(sorted((a, a + width, b + width)))] = side_tag
    return points.reshape(-1, 3), cells, regions.ravel(), boundary
