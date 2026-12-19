"""Direct Gmsh Tet4 filling of registered tube surfaces, from the axis outwards.

There is no initial volume mesh. Each successive region reuses the previous
lateral surface with opposite orientation. Gmsh fills all volumes together.
"""

import math

import numpy as np

from .cad import _extract, _session, algorithm_id
from .schema import EXTERIOR, FLUID, SOLID, WALL, keys, number
from .layers import fractions
from .quality import analyze
from .tube import _count, _profiles


def enabled(geom):
    return geom.get("type") == "tube" and "algorithm" in geom


def _spacing(layer):
    keys(layer, ("layers",), ("first_height", "thickness", "growth"))
    if ("first_height" in layer) == ("thickness" in layer):
        raise ValueError("boundary_layer requires either first_height or thickness")
    growth = number(layer.get("growth", 1.0), "growth")
    if growth < 1:
        raise ValueError("fluid layer growth from the wall must be >= 1")
    f = fractions(layer["layers"], growth)
    if "first_height" in layer:
        total = number(layer["first_height"], "first_height") / float(f[1])
    else:
        total = number(layer["thickness"], "thickness")
    if not math.isfinite(total):
        raise ValueError("unrepresentable layer thickness")
    return f * total


def _geometry(geom):
    keys(
        geom,
        ("type", "algorithm", "stations", "sectors", "axial_size", "size"),
        ("boundary_layer", "wall_layers", "surface_slip"),
    )
    algorithm_id(geom["algorithm"])
    if geom["type"] != "tube":
        raise ValueError("expected tube geometry")
    n = _count(geom["sectors"], "sectors", 3)
    size = number(geom["size"], "size")
    step = number(geom["axial_size"], "axial_size")
    stations = _profiles(geom["stations"])
    if stations[0, 2] > 0:
        wall = _count(geom.get("wall_layers", 1), "wall_layers")
    elif "wall_layers" in geom:
        raise ValueError("wall_layers requires solid thickness")
    else:
        wall = 0
    offsets = _spacing(geom["boundary_layer"]) if "boundary_layer" in geom else np.array([0.0])
    if offsets[-1] >= stations[:, 1].min():
        raise ValueError("boundary_layer reaches the tube axis")
    steps = [math.ceil(float(d) / step) for d in np.diff(stations[:, 0])]
    if n * (sum(steps) + 1) * (len(offsets) + wall) > np.iinfo(np.int32).max // 8:
        raise ValueError("tube surface size exceeds Gmsh indexing limit")
    stations = np.vstack(
        [
            *(
                np.linspace(a, b, count, endpoint=False)
                for a, b, count in zip(stations, stations[1:], steps)
            ),
            stations[-1],
        ]
    )
    x, radius, thickness = stations.T
    radii = radius[:, None] - offsets[::-1]
    if wall:
        outer = radius[:, None] + thickness[:, None] * (np.arange(1, wall + 1) / wall)
        radii = np.column_stack((radii, outer))
    if (
        not np.isfinite(radii).all()
        or np.any(np.diff(radii, axis=1) <= 0)
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError("unresolved spacing in tube geometry")
    # Signed IDs distinguish the fluid core (0), wall-inward layers (1..N)
    # and solid layers (-1..-M) without changing the solver region IDs.
    codes = np.r_[0, np.arange(len(offsets) - 1, 0, -1), -np.arange(1, wall + 1)]
    return x, radii.T, n, size, codes.astype(np.int64)


def _directions(n):
    theta = np.arange(n) * (2 * np.pi / n)
    return np.column_stack((np.cos(theta), np.sin(theta)))


def _side(x, radius, dirs):
    xyz = np.empty((len(x), len(dirs), 3))
    xyz[:, :, 0] = x[:, None]
    xyz[:, :, 1:] = radius[:, None, None] * dirs
    return xyz.reshape(-1, 3)


def _quad(a, b, c, d):
    return np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)


def _lateral(ids):
    nxt = np.roll(ids, -1, axis=1)
    return _quad(ids[:-1], nxt[:-1], nxt[1:], ids[1:])


def _disk(x, radius, dirs, rim, first, size):
    # The only interior rings supplied by the caller are on the two ports.
    # Use fewer points near their centres. The volume has no prescribed grid.
    try:
        from scipy.spatial import Delaunay
    except ImportError as exc:
        raise ValueError(
            "direct tube meshing requires scipy and gmsh. Install eonmesh[direct]"
        ) from exc

    count = max(1, math.ceil(radius / size))
    if count**2 > np.iinfo(np.int32).max // 32:
        raise ValueError("tube port exceeds triangulation index limit")
    # Keep the inner samples strictly inside the polygon even for a coarse
    # rim and a small size. No sample may become a new perimeter vertex.
    inner = radius * min(1.0, math.cos(math.pi / len(rim)) * count / (count - 0.5))
    rows = [np.zeros((1, 2))]
    for j in range(1, count):
        n = max(3, round(2 * np.pi * j))
        theta = (np.arange(n) + 0.1 * j) * (2 * np.pi / n)
        rows.append((inner * j / count) * np.column_stack((np.cos(theta), np.sin(theta))))
    yz = np.vstack(rows)
    local = Delaunay(np.vstack([radius * dirs, yz])).simplices
    ids = np.r_[rim, first + np.arange(len(yz))]
    return np.column_stack((np.full(len(yz), x), yz)), ids[local]


def generate(geom, scale):
    x, radii, n, size, codes = _geometry(geom)
    scale = number(scale, "scale")
    dirs = _directions(n)
    options = {
        "Mesh.Algorithm3D": algorithm_id(geom["algorithm"]),
        "Mesh.MeshSizeMin": size,
        "Mesh.MeshSizeMax": size,
        "Mesh.MeshSizeExtendFromBoundary": 0,
        "Mesh.MeshSizeFactor": 1,
        "Mesh.Optimize": 1,
        "Mesh.OptimizeNetgen": 1,
        "Mesh.ElementOrder": 1,
        "Mesh.RecombineAll": 0,
        "Mesh.MeshOnlyEmpty": 1,
        "Mesh.Renumber": 0,
    }
    with _session(options) as model:
        first = 1

        def surface(nodes, triangles):
            nonlocal first
            face = model.addDiscreteEntity(2)
            if nodes is not None:
                model.mesh.addNodes(2, face, np.arange(first, first + len(nodes)), nodes.ravel())
                first += len(nodes)
            model.mesh.addElementsByType(face, 2, [], triangles.ravel())
            return face

        volumes, exterior = {}, {}
        previous, old = None, None
        for j, radius in enumerate(radii):
            ids = np.arange(first, first + len(x) * n).reshape(-1, n)
            side = surface(_side(x, radius, dirs), _lateral(ids))
            shell = [side]
            if previous is not None:
                shell.append(-previous)
            if j == len(radii) - 1:
                exterior[side] = EXTERIOR if codes[j] < 0 else WALL
            for end in (0, -1):
                if old is None:
                    nodes, tri = _disk(x[end], radius[end], dirs, ids[end], first, size)
                else:
                    nodes = None
                    inner, outer = old[end], ids[end]
                    tri = _quad(inner, outer, np.roll(outer, -1), np.roll(inner, -1))
                cap = surface(nodes, tri if end else tri[:, ::-1])
                exterior[cap] = (11 if codes[j] < 0 else 1) - end
                shell.append(cap)
            volume = model.geo.addVolume([model.geo.addSurfaceLoop(shell)])
            volumes[volume] = j + 1
            previous, old = side, ids
        model.geo.synchronize()
        model.mesh.generate(3)
        p, t, volume_ids, boundary = _extract(model.mesh, volumes, exterior, scale)
    layer = codes[volume_ids - 1]
    return p, t, np.where(layer < 0, SOLID, FLUID).astype(np.int64), boundary, layer


def port_nodes(points, cells, layer, analysis, tags, selected):
    """Identify planar patch interiors while keeping every ring junction fixed."""
    if not set(selected) <= ({1, 2, 11, 12} & set(tags)):
        raise ValueError("direct surface_slip requires planar port IDs 1, 2, 11 or 12")
    partition = analyze(points, cells, layer - layer.min() + 1)
    fixed = np.zeros(len(points), dtype=bool)
    fixed[partition.faces[partition.neighbors >= 0]] = True
    fixed[analysis.faces[np.isin(tags, [WALL, EXTERIOR])]] = True
    patches = {}
    for tag in selected:
        ids = np.unique(analysis.faces[tags == tag])
        patches.update((int(i), tag) for i in ids[~fixed[ids]])
    return patches


def slide_ports(points, cells, regions, layer, analysis, tags, scale, config, evidence):
    from .cad_slip import relocate

    patches = port_nodes(points, cells, layer, analysis, tags, config["surfaces"])
    ends = (points[:, 0].min(), points[:, 0].max())

    def project(face, point):
        end = int(face in (2, 12))
        return [ends[end], point[1], point[2]], [2 * end - 1, 0.0, 0.0]

    updated, result, receipt = relocate(
        points, cells, regions, patches, project, config, scale=scale, physical_tags=tags
    )
    ids = np.zeros(len(points), dtype=np.int64)
    for node, tag in patches.items():
        ids[node] = tag
    evidence.update(before=points, classification=ids, receipt=receipt, feature_tags=tags)
    return updated, result


def audit(geom, scale, points, cells, regions, layer, analysis, tags):
    """Rebuild all layer contacts and the physical port labels without Gmsh."""
    x, radii, n, size, codes = _geometry(geom)
    if (
        layer is None
        or layer.shape != regions.shape
        or layer.dtype.kind != "i"
        or set(layer) != set(codes)
        or not np.array_equal(regions, np.where(layer < 0, SOLID, FLUID))
    ):
        raise ValueError("direct tube layer IDs do not match the prescribed volumes")
    # Give consecutive positive labels to volumes from the axis outwards.
    order = np.argsort(codes)
    block = order[np.searchsorted(codes[order], layer)] + 1
    parts = analyze(points, cells, block)
    dirs = _directions(n)
    expected = np.arange(n * len(x)).reshape(-1, n)
    triangles = np.sort(_lateral(expected), axis=1)
    target = set(map(tuple, triangles.tolist()))
    internal = parts.neighbors >= 0
    owner = block[parts.owners]
    if np.any(block[parts.neighbors[internal]] != owner[internal] + 1):
        raise ValueError("nonadjacent tube layers touch")
    xx = points[parts.faces, 0]
    lateral = np.ptp(xx, axis=1) > 0
    if not np.array_equal(internal, lateral & (owner < len(codes))):
        raise ValueError("tube layer has unexpected free faces or internal caps")
    # Recover the prescribed ring grid by sorting x and polar angle. No
    # tolerance-based joining of exported nodes or ID assumptions about Gmsh.
    for j, radius in enumerate(radii):
        faces = parts.faces[lateral & (owner == j + 1)]
        nodes = np.unique(faces)
        if len(nodes) != n * len(x) or len(faces) != len(triangles):
            raise ValueError("tube layer facet count mismatch")
        xyz = points[nodes]
        theta = np.arctan2(xyz[:, 2], xyz[:, 1])
        sector = np.rint(theta * n / (2 * np.pi)).astype(int) % n
        perm = np.lexsort((sector, xyz[:, 0]))
        if not np.allclose(
            xyz[perm], _side(x, radius, dirs) * scale, rtol=2e-12, atol=scale * 1e-12
        ):
            raise ValueError("tube layer nodes left the prescribed surface")
        inv = np.empty_like(perm)
        inv[perm] = np.arange(len(perm))
        if set(map(tuple, np.sort(inv[np.searchsorted(nodes, faces)], axis=1).tolist())) != target:
            raise ValueError("tube layer triangulation changed")
    xx = points[analysis.faces, 0]
    left, right = (xx == x[0] * scale).all(axis=1), (xx == x[-1] * scale).all(axis=1)
    solid = regions[analysis.owners] == SOLID
    expected = np.where(
        solid,
        np.where(left, 11, np.where(right, 12, EXTERIOR)),
        np.where(left, 1, np.where(right, 2, WALL)),
    )
    if not np.array_equal(tags, expected):
        raise ValueError("unexpected physical tag on tube surface")
    return dict(
        algorithm=geom["algorithm"],
        gmsh_algorithm3d=algorithm_id(geom["algorithm"]),
        core_size_m=size * scale,
        axial_intervals=len(x) - 1,
        sectors=n,
        radial_fluid_thickness_m=(np.diff(radii[codes >= 0, 0])[::-1] * scale).tolist(),
        tetrahedra_by_layer={str(k): int((layer == k).sum()) for k in codes},
    )
