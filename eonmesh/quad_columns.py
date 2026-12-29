"""Column construction for new quad-dominant layers on a triangular reference wall.

The two outer triangles at the FSI trace and the two inner triangles at the
core keep their exact diagonal. A transition uses a strictly interior point,
two tetrahedra and five pyramids. All four side faces remain quadrilateral.
"""

import numpy as np

from .mixed_basis import FACES, geometry
from .quad_surface import candidates, match, shape, summary
from .quality import _metrics


def _grid(stack):
    if not np.array_equal(stack[:-1, :, 3:], stack[1:, :, :3]):
        raise ValueError("nonconsecutive layer columns")
    plane = np.concatenate((stack[:, :, :3], stack[-1:, :, 3:]), axis=0)
    nodes, first, back = np.unique(plane[-1].ravel(), return_index=True, return_inverse=True)
    table = plane.reshape(len(plane), -1)[:, first]
    if (
        not np.array_equal(table[:, back.ravel()], plane.reshape(len(plane), -1))
        or len(np.unique(table)) != table.size
    ):
        raise ValueError("layer column map is not one-to-one")
    return nodes, table


def _cone(box, apex, split_top):
    # Face orientation is outward from the candidate column. Pyramid5
    # uses an inward base cycle, and Tet4 uses the opposite triangle as face 0.
    faces = FACES["hexahedron"]
    quad = [faces[0 if split_top else 1], *faces[2:]]
    tri = [(4, 5, 6), (4, 6, 7)] if split_top else [(0, 3, 2), (0, 2, 1)]
    py = np.column_stack((box[:, quad].reshape(-1, 4)[:, ::-1], np.repeat(apex, 5)))
    tet = np.column_stack((np.repeat(apex, 2), box[:, tri].reshape(-1, 3)))
    return py, tet


def _possible(name, p, cells, ratio=0.0):
    """Reject just the affected columns when a full-domain determinant check fails."""
    ok = np.ones(len(cells), dtype=bool)

    def check(i, j):
        try:
            if name == "tetra":
                ok[i:j] = _metrics(p, cells[i:j])[1] >= ratio
            else:
                geometry(name, p, cells[i:j])
        except ValueError:
            if i + 1 == j:
                ok[i] = False
            else:
                mid = (i + j) // 2
                check(i, mid)
                check(mid, j)

    for begin in range(0, len(cells), 1024):
        check(begin, min(begin + 1024, len(cells)))
    return ok


def _viable(points, grid, locked, cfg):
    """Test cross-sections, all actual layer cells and the two triangular caps."""
    m = grid.shape[1]
    ok = np.ones(m, dtype=bool)
    for j, layer in enumerate(grid):
        quality, warp = shape(points[layer])
        # A planar external quad must occupy exactly the two source wall triangles.
        limit = cfg["pairing"]["max_warp_deg"] if locked or j != len(grid) - 1 else 1e-8
        ok &= (quality > 0) & (quality >= cfg["pairing"]["min_quality"]) & (warp <= limit + 1e-10)
    last = len(grid) - (2 if locked else 1)
    for k in range(last):
        active = np.flatnonzero(ok)
        if not len(active):
            break
        box = np.column_stack((grid[k, active], grid[k + 1, active]))
        if k == 0 or (locked and k == last - 1):
            coordinates = np.vstack((points, points[box].mean(axis=1)))
            apex = len(points) + np.arange(len(box))
            py, tet = _cone(box, apex, k != 0)
            valid = _possible("pyramid", coordinates, py).reshape(-1, 5).all(axis=1)
            valid &= (
                _possible("tetra", coordinates, tet, cfg["min_transition_ratio"])
                .reshape(-1, 2)
                .all(axis=1)
            )
        else:
            valid = _possible("hexahedron", points, box)
        ok[active] = valid
    return ok


def choose(points, stack, cfg):
    wall = stack[-1, :, 3:]
    nodes, table = _grid(stack)
    trial, total = candidates(points, wall, cfg["pairing"])
    ids = np.searchsorted(nodes, trial.quads)
    ok = _viable(points, table[:, ids], cfg["preserve_wall"], cfg)
    valid = trial.select(ok)
    selected, left = match(len(wall), valid, cfg["pairing"])
    report = summary(points, wall, selected, left, total, len(valid.faces))
    report.update(surface_candidates=len(trial.faces), rejected_columns=int(np.count_nonzero(~ok)))
    return selected, left, table[:, np.searchsorted(nodes, selected.quads)], report


def generate(points, stack, cfg, base_count):
    selected, left, grid, report = choose(points, stack, cfg)
    return build_columns(points, stack, cfg, base_count, selected, left, grid, report)


def build_columns(points, stack, cfg, base_count, selected, left, grid, report):
    """Generate only the explicitly selected stacks, leaving other pieces to the caller."""
    pairs = selected.faces
    count = len(pairs)
    layers = len(stack)
    locked = cfg["preserve_wall"]
    expected = base_count + layers * len(left) + (layers + (13 if locked else 6)) * count
    if expected > cfg["max_cells"]:
        raise ValueError("mixed layer cell budget exceeded")
    rows = []
    added = []
    index = len(points)
    all_pairs = np.arange(count)

    # Negative column IDs identify unpaired wall triangles, -1 is the old core.
    def add(name, cells, k, column, source):
        if len(cells):
            rows.append((name, cells, np.full(len(cells), layers - k), column, source))

    for k in range(layers):
        add("wedge", stack[k, left], k, -left - 2, left)
        if not count:
            continue
        if locked and k == layers - 1:
            add("wedge", stack[k, pairs.ravel()], k, np.repeat(all_pairs, 2), pairs.ravel())
            continue
        c = np.column_stack((grid[k], grid[k + 1]))
        if k == 0 or (locked and k == layers - 2):
            added.append(points[c].mean(axis=1))
            py, tet = _cone(c, index + all_pairs, k != 0)
            index += count
            add("pyramid", py, k, np.repeat(all_pairs, 5), np.repeat(pairs[:, 0], 5))
            add("tetra", tet, k, np.repeat(all_pairs, 2), pairs.ravel())
        else:
            add("hexahedron", c, k, all_pairs, pairs[:, 0])
    if sum(len(c) for _, c, *_ in rows) + base_count != expected:
        raise ValueError("incorrect number of generated layer cells")
    arrays = dict(
        wall_triangles=stack[-1, :, 3:],
        paired=pairs,
        unpaired=left,
        quad_levels=grid,
        source_wedges=stack,
        quad_quality=selected.quality,
        warp_deg=selected.warp,
    )
    return np.vstack([points, *added]), rows, arrays, report
