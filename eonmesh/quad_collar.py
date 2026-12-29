"""Compatible side tiles between full quad columns and a variable prism front."""

import numpy as np

from . import quad_front
from .connectivity import TRI_EDGES, incidence
from .mixed_basis import geometry
from .quality import _metrics


def _zones(layer, paths):
    """Reserve one row of complete neighbors along stopped or split sectors."""
    wall = layer.rings[0][layer.columns]
    _, order, _, starts, counts = incidence(wall, TRI_EDGES)
    if np.any(counts > 2):
        raise ValueError("nonmanifold wall for the adaptive quad front")
    n = len(wall)
    other = np.full(3 * n, -1, dtype=int)
    i = starts[counts == 2]
    a, b = order[i], order[i + 1]
    other[a], other[b] = b, a
    columns = layer.columns[:, TRI_EDGES].reshape(-1, 2)
    seam = np.zeros(3 * n, dtype=bool)
    seam[a] = seam[b] = np.any(columns[a] != columns[b, ::-1], axis=1)
    full = np.all(paths >= 0, axis=0)
    blocked = seam | ((other >= 0) & ~full[other // 3])
    convert = full & ~blocked.reshape(n, 3).any(axis=1)
    chosen = np.flatnonzero(convert)
    if not len(chosen):
        raise ValueError("no complete interior stacks available for subdivision")
    neighbor = other.reshape(n, 3)[chosen].ravel()
    rim = np.flatnonzero(neighbor < 0)
    boundary = np.flatnonzero((neighbor >= 0) & ~convert[neighbor // 3])
    across = neighbor[boundary]
    collar = np.unique(across // 3)
    if not np.all(full[collar]) or seam[across].any():
        raise ValueError("collar across an incomplete or separated column")
    retain = ~convert
    retain[collar] = False
    return chosen, collar, np.flatnonzero(retain), rim, boundary, across


def _close(points, stack, links, parents, cfg, budget):
    """Cone each affected prism, sharing cap fans across successive levels.

    The center of a cap belongs to both slabs. Its ring includes exactly
    the midpoints introduced by the neighboring quad columns. Every original
    side away from the conversion stays a single quadrilateral.
    """
    levels, n = stack.shape[:2]
    if not n:
        return points, [], None
    # Every converted edge cuts every internal cross-section except the
    # first layer next to the locked triangular wall.
    marked = links >= 0
    splits = marked[0].sum(axis=1)
    if np.any(marked != marked[:1]) or np.any(splits < 1):
        raise ValueError("incomplete edge splits on a collar")
    # Each modified cap has 3 + splits triangles and is used twice.
    # A divided side has 3 triangles at either end, 2 quads inside.
    ends = levels - 2
    expected = int(
        (
            2
            + 2 * ends * (3 + splits)
            + (levels - 1) * (3 - splits)
            + (6 + 2 * (levels - 3)) * splits
            + 1
        ).sum()
    )
    if expected > budget:
        raise ValueError("adaptive collar exceeds mixed layer budget")
    start = len(points)
    center = np.arange(start, start + ends * n).reshape(ends, n)
    apex = np.arange(start + ends * n, start + (ends + levels - 1) * n).reshape(levels - 1, n)
    caps = points[stack[:ends, :, 3:]].mean(axis=2)
    middle = points[stack[:-1]].mean(axis=2)
    xyz = np.vstack([points, caps.reshape(-1, 3), middle.reshape(-1, 3)])
    rows = []
    local = np.arange(n)

    def add(kind, cells, k, ids):
        src = parents[ids]
        rows.append((kind, cells, np.full(len(cells), levels - k), -src - 2, src))

    def cone(face, k, ids):
        if not len(face):
            return
        tip = apex[k, ids]
        if face.shape[1] == 3:
            add("tetra", np.column_stack((tip, face)), k, ids)
        else:
            add("pyramid", np.column_stack((face[:, ::-1], tip)), k, ids)

    add("wedge", stack[-1], levels - 1, local)
    for k, wedge in enumerate(stack[:-1]):
        lower = links[k - 1] if k else None
        upper = links[k] if k < ends else None
        sides = quad_front._side(wedge, lower, upper)
        for j, (a, b) in enumerate(TRI_EDGES):
            i = np.flatnonzero(~marked[0, :, j])
            cone(wedge[i][:, [a, b, b + 3, a + 3]], k, i)
            i = np.flatnonzero(marked[0, :, j])
            for face in sides[i, j].transpose(1, 0, 2):
                cone(face, k, i)
        for offset, plane, mid in ((0, k - 1, lower), (3, k, upper)):
            tri = wedge[:, offset : offset + 3]
            if mid is None:
                cone(tri if offset else tri[:, ::-1], k, local)
                continue
            for j, (a, b) in enumerate(TRI_EDGES):
                mask = mid[:, j] >= 0
                right = np.where(mask, mid[:, j], tri[:, b])
                faces = np.column_stack((center[plane], tri[:, a], right))
                cone(faces if offset else faces[:, ::-1], k, local)
                faces = np.column_stack((center[plane], right, tri[:, b]))[mask]
                cone(faces if offset else faces[:, ::-1], k, local[mask])
    if sum(len(row[1]) for row in rows) != expected:
        raise ValueError("incorrect collar cell count")
    tet = np.vstack([row[1] for row in rows if row[0] == "tetra"])
    pyr = [row[1] for row in rows if row[0] == "pyramid"]
    if pyr:
        geometry("pyramid", xyz, np.vstack(pyr))
    ratio = float(_metrics(xyz, tet)[1].min())
    if ratio < cfg["min_transition_ratio"]:
        raise ValueError("insufficient collar transition ratio")
    return xyz, rows, ratio


def generate(points, layer, stack, paths, cfg, base_count):
    ids, collar, left, rim, boundary, across = _zones(layer, paths)
    keep_count = int(np.count_nonzero(paths[:, left] >= 0))
    xyz, cells, arrays, report = quad_front.generate(
        points, stack[:, ids], cfg, base_count + keep_count, split_sectors=True
    )
    rows = [(kind, c, level, ids[col], ids[src]) for kind, c, level, col, src in cells]
    remaining = cfg["max_cells"] - base_count - keep_count - sum(len(row[1]) for row in rows)
    mids = arrays["midpoints"]
    links = np.full((len(mids), len(collar), 3), -1, dtype=int)
    links[:, np.searchsorted(collar, across // 3), across % 3] = mids[
        :, boundary // 3, boundary % 3
    ]
    xyz, more, ratio = _close(xyz, stack[:, collar], links, collar, cfg, remaining)
    rows.extend(more)
    arrays.update(
        exterior_sides=rim, subdivided=ids, collar=collar, collar_edge_nodes=links, retained=left
    )
    report.update(
        wall_triangles=len(layer.columns),
        collar_stacks=len(collar),
        residual_stacks=len(left),
        collar_cells=sum(len(r[1]) for r in more),
        collar_min_ratio=ratio,
        subdivided_fraction=len(ids) / len(layer.columns),
    )
    if ratio is not None:
        report["min_transition_ratio"] = min(report["min_transition_ratio"], ratio)
    return xyz, rows, arrays, report, left
