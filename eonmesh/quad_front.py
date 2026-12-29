"""Build three new quad columns per triangular footprint, including sharp seams.

Only layer fronts away from the fixed core and any protected wall acquire new
degrees of freedom. Midpoints are shared by edge, including on open port rims.
"""

from itertools import combinations

import numpy as np

from .connectivity import TRI_EDGES, incidence
from .quad_columns import _grid
from .quad_surface import shape
from .quality import _metrics
from .schema import WALL


def _side(wedge, bottom, top):
    """Outward tiles per side. A split edge uses its midpoint as the fan vertex."""
    a = wedge[:, :3]
    b = np.roll(a, -1, axis=1)
    x = wedge[:, 3:]
    y = np.roll(x, -1, axis=1)
    if bottom is None:
        tiles = [(a, b, top), (b, y, top), (a, top, x)]
    elif top is None:
        tiles = [(a, bottom, x), (bottom, b, y), (bottom, y, x)]
    else:
        tiles = [(a, bottom, top, x), (bottom, b, y, top)]
    return np.stack([np.stack(f, axis=-1) for f in tiles], axis=2)


def _front(points, plane, edges, inverse, start):
    m, n = len(edges), len(plane)
    mid = np.arange(start, start + m)[inverse]
    center = np.arange(start + m, start + m + n)
    cap = np.stack(
        (plane, mid, np.broadcast_to(center[:, None], mid.shape), np.roll(mid, 1, axis=1)), axis=2
    )
    xyz = np.vstack((points[edges].mean(axis=1), points[plane].mean(axis=1)))
    return xyz, mid, cap


def _balance(xyz, wedge, tet, pyr):
    """Move only a new cone apex. Maximize the weakest of its ten Tet4 cells.

    The four corner tetrahedra per pyramid are shape guards, never output
    cells. Their worst mean ratio may not decrease versus the initial apex.
    """
    n = len(wedge)
    anchor = tet[::10, 0]
    initial = xyz[anchor]
    tri = tet.reshape(n, 10, 4)[:, :, 1:]
    base = pyr.reshape(n, 3, 5)[:, :, :4]
    triples = (np.arange(4)[:, None] + np.arange(3)) % 4
    guards = base[:, :, triples].reshape(n, 12, 3)[:, :, ::-1]
    facets = xyz[np.concatenate((tri, guards), axis=1)] - initial[:, None, None]
    a, b, c = np.moveaxis(facets, 2, 0)
    normals = np.cross(b - a, c - a)
    det = np.sum(a * normals, axis=2)
    center = facets.mean(axis=2)
    # The squared length sum of all six edges is 4/3 of the base
    # triangle's sum plus three squared distances to the base centroid.
    fixed = 4 / 3 * np.sum((facets - np.roll(facets, 1, axis=2)) ** 2, axis=(2, 3))

    def score(offset):
        volume6 = det - np.einsum("nfc,nc->nf", normals, offset)
        edges = fixed + 3 * ((center - offset[:, None]) ** 2).sum(axis=2)
        # Monotone in mean ratio for positive determinants, signed otherwise.
        rank = volume6 / edges**1.5
        return rank[:, :10].min(axis=1), rank[:, 10:].min(axis=1)

    offset = np.zeros_like(initial)
    best, guard = score(offset)
    start = best.copy()
    a, b = xyz[wedge[:, :3]], xyz[wedge[:, 3:]]
    mid = (a + b) * 0.5
    axes = np.concatenate((mid - np.roll(mid, 1, axis=1), (b - a).mean(axis=1)[:, None]), axis=1)
    # Search in the prism's local directions to resolve very thin layers.
    for step in (0.16, 0.12, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025):
        origin = offset
        for axis in np.moveaxis(axes, 1, 0):
            for sign in (-step, step):
                trial = origin + sign * axis
                value, proxy = score(trial)
                accept = (value > best + abs(best) * 1e-10) & (proxy >= np.maximum(guard, 0))
                offset = np.where(accept[:, None], trial, offset)
                best[accept] = value[accept]
    xyz[anchor] = initial + offset
    return start, best > start


def generate(points, stack, cfg, base_count, *, split_sectors=False):
    layers, n, _ = stack.shape
    locked = cfg["preserve_wall"]
    # The first and (if needed) last transition each produce 3 pyramids
    # and 10 tets per footprint. A locked wall keeps one complete wedge.
    end = layers - 2 if locked else layers
    expected = base_count + n * (13 * (1 + int(locked)) + 3 * (end - 1) + int(locked))
    if expected > cfg["max_cells"]:
        raise ValueError("subdivided layer cell budget exceeded")
    # Distinct sectors share a wall node but part company at the first
    # inner front. No midpoint is added to that locked outermost wedge.
    base = stack[:-1] if split_sectors else stack
    if split_sectors and (not locked or not np.array_equal(stack[-2, :, 3:], stack[-1, :, :3])):
        raise ValueError("split sectors need a conforming locked wall layer")
    nodes, table = _grid(base)
    wall = stack[-1, :, 3:]
    raw = np.sort(base[-1, :, 3:][:, TRI_EDGES].reshape(-1, 2), axis=1)
    edges, back = np.unique(raw, axis=0, return_inverse=True)
    indices = np.searchsorted(nodes, edges)
    inverse = back.reshape(n, 3)
    extra = []
    index = len(points)
    levels, mids = [], []
    for j in range(1, end + 1):
        xyz, mid, cap = _front(points, stack[j - 1, :, 3:], table[j, indices], inverse, index)
        levels.append(cap)
        mids.append(mid)
        extra.append(xyz)
        index += len(xyz)

    rows = []
    transitions = []
    parent = np.arange(n)

    def add(name, cells, k):
        src = np.repeat(parent, len(cells) // n)
        rows.append((name, cells, np.full(len(cells), layers - k), src, src))

    for k, wedge in enumerate(stack):
        if locked and k == layers - 1:
            add("wedge", wedge, k)
        elif 0 < k < end:
            add("hexahedron", np.concatenate((levels[k - 1], levels[k]), axis=2).reshape(-1, 8), k)
        else:
            extra.append(points[wedge].mean(axis=1))
            apex = index + parent
            index += n
            if k == 0:
                tri = wedge[:, [0, 2, 1]]
                cap = levels[0][:, :, ::-1]
                side = _side(wedge, None, mids[0])
            else:
                tri = wedge[:, 3:]
                cap = levels[-1]
                side = _side(wedge, mids[-1], None)
            faces = np.concatenate((tri[:, None], side.reshape(n, 9, 3)), axis=1)
            add("tetra", np.column_stack((np.repeat(apex, 10), faces.reshape(-1, 3))), k)
            add("pyramid", np.column_stack((cap.reshape(-1, 4), np.repeat(apex, 3))), k)
            transitions.append((wedge, rows[-2][1], rows[-1][1]))
    if sum(len(c) for _, c, *_ in rows) + base_count != expected:
        raise ValueError("incorrect number of subdivided layer cells")
    xyz = np.vstack([points, *extra])
    quality = np.array([shape(xyz[cap.reshape(-1, 4)])[0].reshape(n, 3) for cap in levels])
    if quality.min() <= 0 or quality.min() < cfg["min_subquad_quality"]:
        raise ValueError("insufficient subdivided front quality")
    before, moved = zip(*(_balance(xyz, *data) for data in transitions), strict=True)
    baseline = float(np.min(before))
    ratio = min(float(_metrics(xyz, c)[1].min()) for kind, c, *_ in rows if kind == "tetra")
    if ratio < cfg["min_transition_ratio"]:
        raise ValueError("insufficient subdivided transition ratio")
    arrays = dict(
        wall_triangles=wall,
        source_wedges=stack,
        midpoints=np.asarray(mids),
        quad_levels=np.asarray(levels),
        quad_quality=quality,
    )
    report = dict(
        source_triangles=n,
        quads_per_front=3 * n,
        quad_fronts=end,
        hexahedral_layers=end - 1,
        adjusted_apices=int(np.count_nonzero(moved)),
        centroid_min_ratio=12 * float(np.cbrt(baseline / 2)) ** 2 if baseline > 0 else None,
        min_quad_quality=float(quality.min()),
        min_transition_ratio=ratio,
        split_edges_per_front=len(edges),
    )
    return xyz, rows, arrays, report


def _replace(points, remaining, corners, pieces, wall):
    """Replace only a complete exterior facet and verify its oriented area."""
    old = [remaining.pop(f) for f in combinations(sorted(corners), 3) if f in remaining]
    if len(old) != len(corners) - 2 or len({v[1] for v in old}) != 1 or any(v[2] for v in old):
        raise ValueError("incomplete or conflicting exterior facet")
    tag = old[0][1]
    if (tag == WALL) != wall:
        raise ValueError("rim and wall traces differ")

    def areas(faces):
        x = points[faces]
        return np.cross(x[:, 1:-1] - x[:, :1], x[:, 2:] - x[:, :1]).reshape(-1, 3)

    before = areas([v[0] for v in old])
    after = areas(pieces)
    normal = before.sum(axis=0)
    area = np.linalg.norm(normal)
    start = points[corners[0]]
    size = np.ptp(points[corners], axis=0).max()
    if (
        area <= 0
        or (before @ normal <= 0).any()
        or (after @ normal <= 0).any()
        or np.linalg.norm(after.sum(axis=0) - normal) > area * 2e-9
        or np.max(abs((points[pieces] - start) @ normal)) > 1e-10 * size * area
    ):
        raise ValueError("subdivided facet changes orientation or planar support")
    for face in pieces.tolist():
        key = tuple(sorted(face))
        if key in remaining:
            raise ValueError("duplicate subdivided boundary facet")
        remaining[key] = (tuple(face), tag, False)


def refine_traces(points, remaining, arrays, locked):
    """Construct the expected port tiles and the optional exterior subquads."""
    wall = arrays["wall_triangles"]
    mids = arrays["midpoints"]
    stack = arrays["source_wedges"]
    _, order, _, starts, counts = incidence(wall, TRI_EDGES)
    if (counts > 2).any():
        raise ValueError("nonmanifold triangular front")
    # An adaptive subregion may also have interior edges incident on a
    # transition row. Only the original port rims are physical boundary.
    rim = arrays.get("exterior_sides", order[starts[counts == 1]])
    for k in range(len(stack) - int(locked)):
        tiles = _side(stack[k], mids[k - 1] if k else None, mids[k] if k < len(mids) else None)
        for i, j in zip(rim // 3, rim % 3, strict=True):
            a, b = TRI_EDGES[j]
            corners = stack[k, i, [a, b, b + 3, a + 3]]
            _replace(points, remaining, corners, tiles[i, j], False)
    if not locked:
        for tri, faces in zip(wall, arrays["quad_levels"][-1], strict=True):
            _replace(points, remaining, tri, faces, True)
