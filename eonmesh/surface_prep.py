"""Prepare one connected, orientable triangular lumen in its original units."""

from pathlib import Path

import meshio
import numpy as np

from .schema import WALL, is_outlet, keys

_EPS = 64 * np.finfo(float).eps
_PLANAR_TOL = 1e-5  # relative to the opening's bounding-box diagonal


def _valid_tag(tag):
    return tag in (1, WALL) or is_outlet(tag)


def _read_vtp(path, face_data):
    """Load XML PolyData using VTK 9 without triangulating or reordering cells."""
    try:
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    except ImportError as exc:
        raise ValueError("VTP input requires pip install 'eonmesh[vtp]'") from exc

    reader = vtkXMLPolyDataReader()
    if not reader.CanReadFile(str(path)):
        raise ValueError(f"cannot read XML PolyData {path}")
    reader.SetFileName(str(path))
    errors = []
    reader.AddObserver("ErrorEvent", lambda _, event: errors.append(event))
    reader.Update()
    data = reader.GetOutput()
    if errors or reader.GetErrorCode() or not data.GetNumberOfPoints():
        raise ValueError(f"invalid or empty XML PolyData {path}")

    polygons = data.GetPolys()
    offsets = vtk_to_numpy(polygons.GetOffsetsArray())
    count = data.GetNumberOfPolys()
    if not count or count != data.GetNumberOfCells() or not np.all(np.diff(offsets) == 3):
        raise ValueError("VTP surface must contain only linear triangles")
    cells = vtk_to_numpy(polygons.GetConnectivityArray()).reshape(count, 3).copy()
    points = vtk_to_numpy(data.GetPoints().GetData()).copy()
    cell_data = {}
    if isinstance(face_data, str) and face_data:
        array = data.GetCellData().GetArray(face_data)
        if array is None or array.GetNumberOfComponents() != 1:
            raise ValueError(f"missing or non-scalar VTP face_data array {face_data!r}")
        cell_data[face_data] = [vtk_to_numpy(array).copy()]
    return meshio.Mesh(points, [("triangle", cells)], cell_data=cell_data)


def _read(path, face_data, face_map=None):
    try:
        # meshio probes ASCII STL as a uint32 binary count before parsing.
        with np.errstate(over="ignore"):
            if Path(path).suffix.lower() == ".vtp":
                mesh = _read_vtp(path, face_data)
            else:
                mesh = meshio.read(path)
    except (meshio.ReadError, SystemExit) as exc:
        raise ValueError(f"cannot read triangle surface {path}") from exc
    if not mesh.cells or any(block.type != "triangle" for block in mesh.cells):
        raise ValueError("surface must contain only linear triangles")
    xyz = np.asarray(mesh.points, dtype=float)
    cells = np.concatenate([block.data for block in mesh.cells])
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("surface points must have three finite coordinates")
    if (
        not len(cells)
        or cells.shape != (len(cells), 3)
        or cells.dtype.kind not in "iu"
        or cells.min() < 0
        or cells.max() >= len(xyz)
    ):
        raise ValueError("invalid or empty surface connectivity")

    # STL may repeat every vertex. Only weld exact matches, never bridge narrow gaps.
    points, remap = np.unique(xyz, axis=0, return_inverse=True)
    triangles = remap.ravel()[cells]
    if len(np.unique(triangles)) != len(points):
        raise ValueError("surface has unreferenced points")
    a, b, c = points[triangles.T]
    u, v = b - a, c - a
    areas = np.linalg.norm(np.cross(u, v), axis=1)
    scale = np.sum(u * u + v * v, axis=1)
    if not np.isfinite(areas).all() or np.any(areas <= _EPS * scale):
        raise ValueError("degenerate surface triangle")
    if len(np.unique(np.sort(triangles, axis=1), axis=0)) != len(triangles):
        raise ValueError("duplicate surface triangle")

    if face_data is None:
        if face_map is not None:
            raise ValueError("face_map requires face_data")
        markers = np.full(len(triangles), WALL, dtype=np.int64)
    else:
        if not isinstance(face_data, str) or not face_data or face_data not in mesh.cell_data:
            raise ValueError(f"missing surface face_data array {face_data!r}")
        data = np.concatenate(mesh.cell_data[face_data]).reshape(-1)
        if (
            len(data) != len(triangles)
            or data.dtype.kind not in "iuf"
            or not np.isfinite(data).all()
            or not np.all(data == np.floor(data))
        ):
            raise ValueError("face_data requires one integer tag (1, 2, 3 or 100+) per triangle")
        values, inverse = np.unique(data, return_inverse=True)
        names = [str(int(tag)) for tag in values]
        if face_map is not None:
            if not isinstance(face_map, dict) or set(face_map) != set(names):
                raise ValueError(f"face_map must cover exactly the source IDs {names}")
            target = [face_map[name] for name in names]
        else:
            target = [int(tag) for tag in values]
        if not all(type(tag) is int and _valid_tag(tag) for tag in target):
            raise ValueError("face_data must map to tags 1, 2, 3 or 100+")
        markers = np.array(target, dtype=np.int64)[inverse.ravel()]
    return points, triangles, markers


def _orient(triangles, npoints):
    """Pair half-edges and propagate winding constraints through the dual graph."""
    starts = triangles.ravel()
    ends = triangles[:, [1, 2, 0]].ravel()
    edge = np.sort(np.column_stack((starts, ends)), axis=1)
    order = np.lexsort(edge.T[::-1])
    paired = np.all(edge[order[:-1]] == edge[order[1:]], axis=1)
    if np.any(paired[1:] & paired[:-1]):
        raise ValueError("non-manifold surface edge")
    i, j = order[:-1][paired], order[1:][paired]
    mate = np.full(len(starts), -1, dtype=np.intp)
    mate[i], mate[j] = j, i
    same = (starts == starts[mate]).reshape(-1, 3)
    adjacent = (mate // 3).reshape(-1, 3)
    parity = np.full(len(triangles), -1, dtype=np.int8)
    parity[0] = 0
    stack = [0]
    while stack:
        f = stack.pop()
        for e, g in enumerate(adjacent[f]):
            if g == -1:
                continue
            required = parity[f] ^ same[f, e]
            if parity[g] == -1:
                parity[g] = required
                stack.append(g)
            elif parity[g] != required:
                raise ValueError("non-orientable surface")
    if np.any(parity < 0):
        raise ValueError("disconnected surface, expected one lumen")

    # Every vertex must have a single fan. Starting from its incoming boundary
    # edge (if present), walk around each vertex through paired half-edges.
    flip = parity.astype(bool)
    start = np.where(flip.repeat(3), ends, starts)
    indices = np.arange(len(start)).reshape(-1, 3)
    nxt = np.where(flip[:, None], indices[:, [2, 0, 1]], indices[:, [1, 2, 0]]).ravel()
    rim = np.flatnonzero(mate < 0)
    active = np.empty(npoints, dtype=np.intp)
    active[start] = indices.ravel()
    active[start[nxt[rim]]] = nxt[rim]
    visited = np.zeros(len(start), dtype=bool)
    while active.size:
        visited[active] = True
        across = mate[active]
        active = nxt[across[across >= 0]]
        active = active[~visited[active]]
    if not visited.all():
        raise ValueError("non-manifold surface vertex")
    # Cap triangles traverse boundary edges in the opposite direction to the wall.
    boundary = dict(zip(start[nxt[rim]].tolist(), start[rim].tolist()))
    triangles[flip] = triangles[flip, ::-1]
    return boundary


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _openings(points, boundary):
    loops = []
    while boundary:
        v = min(boundary)
        loop = [v]
        while (v := boundary.pop(v)) != loop[0]:
            loop.append(v)
        xyz = points[loop]
        center = points[sorted(loop)].mean(axis=0)
        scale = np.linalg.norm(np.ptp(xyz, axis=0))
        centered = (xyz - center) / scale
        basis = np.linalg.svd(centered, full_matrices=False)[2]
        error = float(np.abs(centered @ basis[2]).max())
        uv = centered @ basis[:2].T
        area = _cross(uv, np.roll(uv, -1, axis=0)).sum() / 2
        if area < 0:
            uv[:, 1] *= -1
        info = {
            "center": center.tolist(),
            "vertices": len(loop),
            "area": float(abs(area) * scale**2),
            "planarity_error": float(error * scale),
            "planar": error <= _PLANAR_TOL,
        }
        loops.append((info, np.array(loop), uv))
    loops.sort(key=lambda item: item[0]["center"])
    for index, (info, _, _) in enumerate(loops, 1):
        info["id"] = index
    return loops


def _simple(uv):
    """Reject intersections between nonadjacent projected polygon edges."""
    ends = np.roll(uv, -1, axis=0)
    for i, (a, b) in enumerate(zip(uv, ends)):
        others = slice(i + 2, len(uv) - (i == 0))
        c, d = uv[others], ends[others]
        overlap = np.all(
            np.maximum(np.minimum(a, b), np.minimum(c, d))
            <= np.minimum(np.maximum(a, b), np.maximum(c, d)) + _EPS,
            axis=1,
        )
        ac, ad = _cross(b - a, c - a), _cross(b - a, d - a)
        ca, cb = _cross(d - c, a - c), _cross(d - c, b - c)
        ab_side = (np.minimum(ac, ad) <= _EPS) & (np.maximum(ac, ad) >= -_EPS)
        cd_side = (np.minimum(ca, cb) <= _EPS) & (np.maximum(ca, cb) >= -_EPS)
        if np.any(overlap & ab_side & cd_side):
            raise ValueError("self-intersecting opening")


def _cap(loop, uv):
    """Clip convex ears of a simple polygon, retaining intermediate rim vertices."""
    _simple(uv)
    live = list(range(len(loop)))
    triangles = []
    while len(live) >= 3:
        for i, current in enumerate(live):
            ids = [live[i - 1], current, live[(i + 1) % len(live)]]
            a, b, c = uv[ids]
            if _cross(b - a, c - a) <= _EPS:
                continue
            candidates = uv[live]
            inside = (
                (_cross(b - a, candidates - a) >= -_EPS)
                & (_cross(c - b, candidates - b) >= -_EPS)
                & (_cross(a - c, candidates - c) >= -_EPS)
            )
            if inside.sum() == 3:
                triangles.append(loop[ids])
                live.pop(i)
                break
        else:
            raise ValueError("cannot triangulate opening without degenerate faces")
    return np.array(triangles)


def _assign(ports, count):
    if not isinstance(ports, list) or len(ports) > count:
        raise ValueError("ports must be a list assigning each opening id exactly once")
    assigned = {}
    for port in ports:
        keys(port, ("id", "tag"))
        index, tag = port["id"], port["tag"]
        if type(index) is not int or not 1 <= index <= count or index in assigned:
            raise ValueError("invalid or duplicate opening id")
        if type(tag) is not int or not _valid_tag(tag) or tag in assigned.values():
            raise ValueError("invalid or duplicate port tag")
        assigned[index] = tag
    if len(assigned) != count:
        raise ValueError("assign every opening an explicit port id and tag")
    return assigned


def inspect(path: Path) -> dict:
    """Describe openings in lexicographic order of the mean of their vertices."""
    points, triangles, _ = _read(path, None)
    loops = _openings(points, _orient(triangles, len(points)))
    return {
        "points": len(points),
        "triangles": len(triangles),
        "openings": [info for info, _, _ in loops],
    }


def prepare(path: Path, ports: list, face_data: str | None = None, face_map: dict | None = None,
            *, kernel="python"):
    """Return welded points, closed outward triangles, and one marker per triangle."""
    if kernel not in ("python", "native"):
        raise ValueError("surface kernel must be python or native")
    orient, triangulate = _orient, _cap
    if kernel == "native":
        from _eonmesh import cap as triangulate, orient_surface

        def orient(faces, count):
            oriented, rim = orient_surface(faces, count)
            faces[:] = oriented
            return rim

    points, triangles, markers = _read(path, face_data, face_map)
    loops = _openings(points, orient(triangles, len(points)))
    tags = _assign(ports, len(loops))
    if (set(tags.values()) - {WALL}).intersection(np.unique(markers)):
        raise ValueError("duplicate port tag already present in face_data")
    caps, codes = [], []
    for info, loop, uv in loops:
        if not info["planar"]:
            raise ValueError(f"non-planar opening {info['id']}, trim the surface before capping")
        cap = triangulate(loop, uv)
        caps.append(cap)
        codes.append(np.full(len(cap), tags[info["id"]], dtype=np.int64))
    if caps:
        triangles = np.vstack([triangles, *caps])
        markers = np.concatenate([markers, *codes])
        if orient(triangles, len(points)):
            raise ValueError("surface is not closed after capping")

    # Translate before accumulating signed volumes to avoid large origin offsets.
    a, b, c = (points - points[0])[triangles.T]
    signed = np.einsum("ij,ij->i", a, np.cross(b, c))
    total = signed.sum()
    if not np.isfinite(total) or abs(total) <= _EPS * np.abs(signed).sum():
        raise ValueError("surface encloses zero or indeterminate volume")
    if total < 0:
        triangles = triangles[:, ::-1].copy()
    return points, triangles, markers
