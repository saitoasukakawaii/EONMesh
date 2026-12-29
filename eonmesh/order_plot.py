"""Render actual Tri6 interpolation on clipped Tet4/Tet10 and tube surfaces."""

import numpy as np

from .quality import _OUTWARD
from .tet10_quality import EDGE_ORDER
from .tri6 import EDGES

WALL_FIELDS = ("ErrorUpperBound_um", "WitnessError_um", "SamplingMiss_um", "TraceOrder")
_LOCAL = np.zeros((4, 4), dtype=np.intp)
for _k, (_i, _j) in enumerate(EDGE_ORDER, 4):
    _LOCAL[_i, _j] = _LOCAL[_j, _i] = _k
_FACE6 = np.column_stack([_OUTWARD, _LOCAL[_OUTWARD[:, EDGES[:, 0]], _OUTWARD[:, EDGES[:, 1]]]])


def shape(bary):
    return np.column_stack([bary * (2 * bary - 1), 4 * np.prod(bary[:, EDGES], axis=2)])


def _grid(n):
    """Reference triangles and perimeter-only wireframe of a quadratic face."""
    ij = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    ids = {p: k for k, p in enumerate(ij)}
    bary = np.array([(n - i - j, i, j) for i, j in ij]) / n
    triangles = []
    for i, j in ij:
        if i + j < n:
            triangles.append([ids[i, j], ids[i + 1, j], ids[i, j + 1]])
        if i + j < n - 1:
            triangles.append([ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]])
    arc = (
        [ids[k, 0] for k in range(n)]
        + [ids[n - k, k] for k in range(n)]
        + [ids[0, n - k] for k in range(n)]
    )
    lines = np.column_stack([arc, np.roll(arc, -1)])
    return shape(bary), np.array(triangles), lines


def _volume(mesh, axis, limit, field):
    corner_ids, pieces = [], []
    # Cancel interfaces by original corners before sampling the curved faces.
    for block, values, source in zip(
        mesh.cells, mesh.cell_data[field], mesh.cell_data["SourceCellID"], strict=True
    ):
        con = block.data
        x = mesh.points[con, axis]
        if block.type == "tetra10":
            center = -0.125 * x[:, :4].sum(axis=1) + 0.25 * x[:, 4:].sum(axis=1)
            faces = _FACE6
        elif block.type == "tetra":
            center = x.mean(axis=1)
            faces = _OUTWARD
        else:
            raise ValueError("unexpected cell type in elevated volume")
        keep = center <= limit
        cells = con[keep][:, faces].reshape(-1, faces.shape[1])
        corner_ids.append(cells[:, :3])
        pieces.append((cells, np.repeat(values[keep], 4), np.repeat(source[keep], 4)))
    _, first, count = np.unique(
        np.sort(np.vstack(corner_ids), axis=1), axis=0, return_counts=True, return_index=True
    )
    if np.any(count > 2):
        raise ValueError("nonmanifold Tet4/Tet10 face")
    exterior = np.zeros(sum(map(len, corner_ids)), bool)
    exterior[first[count == 1]] = True
    start = 0
    result = []
    for cells, values, ids in pieces:
        sel = exterior[start : start + len(cells)]
        result.append((cells[sel], values[sel], ids[sel]))
        start += len(cells)
    return result


def _surface(skin, axis, limit, field, tag):
    pieces = []
    best = None
    for j, block in enumerate(skin.cells):
        data = {k: v[j] for k, v in skin.cell_data.items()}
        con = block.data
        if block.type == "triangle6":
            center = skin.points[con, axis] @ shape(np.full((1, 3), 1 / 3))[0]
            order = 2
        elif block.type == "triangle":
            center = skin.points[con, axis].mean(axis=1)
            order = 1
        else:
            raise ValueError("unexpected cell type in elevated surface")
        keep = (data["ErrorPatchCount"] > 0) & (center <= limit)
        if tag is not None:
            keep &= data["BoundaryID"] == tag
        values = {
            "ErrorUpperBound_um": data["ErrorUpperBound_m"] * 1e6,
            "WitnessError_um": data["WitnessError_m"] * 1e6,
            "SamplingMiss_um": (data["WitnessError_m"] - data["SampledError_m"]) * 1e6,
            "TraceOrder": np.full(len(con), order),
        }
        pieces.append((con[keep], values[field][keep], data["SourceFaceID"][keep]))
        if keep.any():
            k = int(np.where(keep, data["WitnessError_m"], -1).argmax())
            value = float(data["WitnessError_m"][k]) * 1e6
            identity = int(data["SourceFaceID"][k])
            if best is None or (value, -identity) > (best[0], -best[1]):
                b = data["WitnessBarycentric"][k]
                best = (
                    value,
                    identity,
                    (shape(b[None])[0] if order == 2 else b) @ skin.points[con[k]],
                )
    return pieces, best


def shell(data, field, axis, cut):
    """Use shape-function samples for display only, keeping true source IDs."""
    surface = field in WALL_FIELDS
    mesh = data["order_boundary" if surface else "mesh"]
    xyz = mesh.points[:, axis]
    limit = xyz.min() + np.ptp(xyz) * cut if cut < 1.0 else np.inf
    best = None
    if surface:
        pieces, best = _surface(mesh, axis, limit, field, data.get("wall_tag"))
    else:
        pieces = _volume(mesh, axis, limit, field)
    count = sum(len(c) for c, v, s in pieces if c.shape[1] == 6)
    degree = min(6, max(2, int(np.sqrt(400000 / max(1, count)))))
    grid, local, perimeter = _grid(degree)
    points, tri, values, edges, labels = [], [], [], [], []
    offset = 0
    for cells, val, source in pieces:
        if not len(cells):
            continue
        if cells.shape[1] == 6:
            q = (grid @ mesh.points[cells]).reshape(-1, 3)
            face = local
            line = perimeter
            width = len(grid)
        else:
            q = mesh.points[cells].reshape(-1, 3)
            face = np.array([[0, 1, 2]])
            line = EDGES
            width = 3
        idx = offset + np.arange(len(cells))[:, None, None] * width
        points.append(q)
        tri.append((idx + face).reshape(-1, 3))
        edges.append((idx + line).reshape(-1, 2))
        values.append(np.repeat(val, len(face)))
        labels.append(np.column_stack([np.repeat(source, width), np.repeat(val, width)]))
        offset += len(q)
    if not points:
        return (
            mesh.points,
            np.empty((0, 3), int),
            np.array([]),
            np.empty((0, 2), int),
            np.empty((0, 2)),
            None,
        )
    return (
        np.vstack(points),
        np.vstack(tri),
        np.concatenate(values),
        np.vstack(edges),
        np.vstack(labels),
        best,
    )
