"""Layered Tet4 meshing of a pair of conforming CAD volumes.

Only discretize the CAD surfaces first. Build the solid and core as two
constrained Delaunay volumes and insert the prescribed interface columns.
"""

import numpy as np

from .collision import check_intersections
from .config import FLUID, SOLID, WALL, keys, number
from .layers import fractions
from .quality import _metrics
from .surface import _directions, normals
from .surface_layers import port_geometry


def enabled(geom):
    return geom.get("type") == "cad" and "boundary_layer" in geom


def settings(geom):
    layer = geom["boundary_layer"]
    keys(layer, ("layers", "first_height"), ("growth", "smoothing_iterations"))
    if any(name in geom for name in ("near_wall", "surface_slip")):
        raise ValueError("CAD boundary_layer cannot be combined with near_wall or surface_slip")
    if geom.get("algorithm", "delaunay") != "delaunay" or geom.get("kernel", "python") != "python":
        raise ValueError("CAD boundary_layer requires Delaunay and the Python kernel")
    first = number(layer["first_height"], "first_height")
    growth = number(layer.get("growth", 1.0), "growth")
    if growth < 1:
        raise ValueError("growth must be at least one from wall to core")
    f = fractions(layer["layers"], growth)
    smooth = layer.get("smoothing_iterations", 4)
    if type(smooth) is not int or not 0 <= smooth <= 100:
        raise ValueError("smoothing_iterations must be in [0,100]")
    if f[1] <= 0 or not np.isfinite(first / f[1]):
        raise ValueError("unrepresentable CAD boundary layer")
    return f * (first / f[1]), smooth


def _oriented(points, faces):
    from .surface_prep import _orient

    ids, local = np.unique(faces, return_inverse=True)
    local = local.reshape(-1, 3)
    if _orient(local, len(ids)):
        raise ValueError("open CAD surface around a layer volume")
    f = ids[local]
    volume = np.sum((points[f[:, 0]] - points[ids].mean(axis=0)) * normals(points, f))
    if not np.isfinite(volume) or volume == 0:
        raise ValueError("empty CAD volume")
    return f if volume > 0 else f[:, ::-1].copy()


def _surfaces(model, regions, exterior):
    if sorted(regions.values()) != [FLUID, SOLID]:
        raise ValueError("CAD boundary_layer requires one fluid and one solid volume")
    mesh = model.mesh
    mesh.generate(2)
    ids, xyz, _ = mesh.getNodes(returnParametricCoord=False)
    order = np.argsort(ids)
    ids = ids[order]
    points = xyz.reshape(-1, 3)[order]
    faces = []
    tags = []
    for _, entity in model.getEntities(2):
        types, _, nodes = mesh.getElements(2, entity)
        if list(types) != [2]:
            raise ValueError("expected CAD surface triangles")
        idx = np.searchsorted(ids, nodes[0])
        if np.any(idx >= len(ids)) or not np.array_equal(ids[idx], nodes[0]):
            raise ValueError("CAD surface has an unknown vertex")
        faces.append(idx.reshape(-1, 3))
        tags.append(np.full(len(faces[-1]), exterior.get(entity, WALL)))
    return points, np.vstack(faces), np.concatenate(tags)


def _move_ports(points, tri, anchors, displacement):
    """Harmonic extension to the interior of each flat port fixes all rims."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve

    free = np.setdiff1d(tri, anchors)
    if not len(free):
        return
    i, j = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    a = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(points),) * 2).tocsr()
    a = a + a.T
    lap = diags(np.asarray(a.sum(axis=1)).ravel()) - a
    displacement[free] = spsolve(lap[free][:, free], a[free][:, anchors] @ displacement[anchors])
    if not np.isfinite(displacement[free]).all():
        raise ValueError("singular port extension")


def _rim_edges(edge_tags):
    pairs = []
    tags = []
    for edge, labels in edge_tags.items():
        if len(labels) == 1:
            pairs.append(edge)
            tags.append(labels[0])
        elif len(set(labels)) != 1 or len(labels) != 2:
            raise ValueError("adjacent or nonmanifold ports")
    if not pairs:
        raise ValueError("missing port rims")
    return np.array(pairs), np.array(tags)


def _band(wall, rims, upper, lower):
    # A single vertex order gives matching diagonals across adjoining columns.
    base = np.sort(wall, axis=1)
    i, j, k = wall.T
    reverse = (i > j) ^ (j > k) ^ (i > k)
    a, b, c = lower[base].T
    u, v, w = upper[base].T
    block = np.column_stack((a, b, c, w, a, v, b, w, a, u, v, w)).reshape(-1, 3, 4)
    block[reverse] = block[reverse][:, :, [1, 0, 2, 3]]
    i, j = np.sort(rims, axis=1).T
    ends = np.vstack(
        [
            np.column_stack((lower[i], lower[j], upper[j])),
            np.column_stack((lower[i], upper[i], upper[j])),
        ]
    )
    return block.reshape(-1, 4), ends


def _fill(points, core, solid, options, balls):
    from . import cad

    config = {
        **options,
        "Mesh.MeshOnlyEmpty": 1,
        "Mesh.Renumber": 0,
        "Mesh.Optimize": 1,
        "Mesh.Algorithm3D": 1,
    }
    with cad._session(config) as model:
        if balls:
            cad._background(model, balls, [])
        volumes = {}
        for label, tri in ((FLUID, core), (SOLID, solid)):
            face = model.addDiscreteEntity(2)
            ids = np.unique(tri)
            model.mesh.addNodes(2, face, ids + 1, points[ids].ravel())
            model.mesh.addElementsByType(face, 2, [], (tri + 1).ravel())
            volume = model.geo.addVolume([model.geo.addSurfaceLoop([face])])
            volumes[volume] = label
        model.geo.synchronize()
        if len(model.mesh.getElements(3)[0]):
            raise ValueError("unexpected preexisting volume mesh")
        model.mesh.generate(3)
        xyz, tets, regions, _ = cad._extract(model.mesh, volumes, {}, 1.0)
    if not np.array_equal(xyz[: len(points)], points):
        raise ValueError("Delaunay changed prescribed layer nodes")
    return xyz, tets, regions


def generate(data, config, scale, options, balls):
    offsets, smooth = settings(config)
    points, tri, tags = data
    fluid = (tags == 1) | (tags == 2) | (tags == WALL) | (tags >= 100)
    faces = _oriented(points, tri[fluid])
    ftag = tags[fluid]
    caps = faces[ftag != WALL]
    wall = faces[ftag == WALL]
    solid = _oriented(points, tri[(~fluid) | (tags == WALL)])
    nodes = np.unique(wall)
    planes, edges = port_geometry(points, faces, ftag, nodes)
    rims, rim_tags = _rim_edges(edges)
    directions = _directions(points, wall, nodes, planes, smooth, "angle")
    displacement = np.zeros_like(points)
    displacement[nodes] = -directions * offsets[-1]
    _move_ports(points, caps, nodes, displacement)
    # Number both prescribed surfaces before all free volume vertices.
    solid_ids = np.unique(solid)
    core_ids = np.unique(faces)
    upper = np.full(len(points), -1, dtype=np.int64)
    lower = upper.copy()
    n = len(nodes)
    upper[nodes] = np.arange(n)
    lower[nodes] = n + np.arange(n)
    rest = np.setdiff1d(solid_ids, nodes)
    other = np.setdiff1d(core_ids, nodes)
    upper[rest] = 2 * n + np.arange(len(rest))
    lower[other] = 2 * n + len(rest) + np.arange(len(other))
    xyz = np.vstack(
        (
            points[nodes],
            points[nodes] + displacement[nodes],
            points[rest],
            (points + displacement)[other],
        )
    )
    if np.any(np.einsum("ij,ij->i", normals(xyz, lower[faces]), normals(points, faces)) <= 0):
        raise ValueError("CAD inward offset reversed a face, reduce the layer thickness")
    boundary_faces = [upper[tri[~fluid]], lower[caps]]
    boundary_tags = [tags[~fluid], ftag[ftag != WALL]]
    extra = []
    blocks = []
    shells = [upper[solid], lower[faces]]
    start = upper
    for level, dist in enumerate(offsets[1:], 1):
        if level == len(offsets) - 1:
            end = lower
        else:
            end = np.full_like(upper, -1)
            end[nodes] = len(xyz) + len(extra) * n + np.arange(n)
            extra.append(points[nodes] - dist * directions)
            shells.append(end[wall])
        cells, strip = _band(wall, rims, start, end)
        blocks.append(cells)
        boundary_faces.append(strip)
        boundary_tags.append(np.tile(rim_tags, 2))
        shells.append(strip)
        start = end
    test = np.vstack([xyz, *extra])
    for block in blocks:
        _metrics(test, block)
    check_intersections(test, np.vstack(shells), context="CAD boundary layers")
    reserved = len(xyz)
    xyz, tets, regions = _fill(xyz, lower[faces], upper[solid], options, balls)
    # Move internal column IDs past the two unstructured volume interiors.
    for block in [*blocks, *boundary_faces]:
        block[block >= reserved] += len(xyz) - reserved
    xyz = np.vstack([xyz, *extra])
    boundary = dict(
        zip(
            map(tuple, np.sort(np.vstack(boundary_faces), axis=1).tolist()),
            np.concatenate(boundary_tags).tolist(),
        )
    )
    layer = np.concatenate(
        [
            np.where(regions == FLUID, 0, -1),
            *[np.full(len(block), k + 1, dtype=np.int64) for k, block in enumerate(blocks)],
        ]
    )
    return (
        xyz * scale,
        np.vstack([tets, *blocks]),
        np.where(layer < 0, SOLID, FLUID),
        boundary,
        layer,
    )


def _canonical(tets):
    rows = np.sort(tets, axis=1)
    return rows[np.lexsort(rows.T)]


def audit(geom, scale, points, cells, regions, layer, analysis, tags):
    """Replay column displacement, tetrahedra and rim labels from the exported mesh."""
    offsets, smooth = settings(geom)
    offsets *= scale
    count = len(offsets) - 1
    if (
        layer is None
        or layer.shape != regions.shape
        or layer.dtype.kind != "i"
        or set(layer) != set(range(-1, count + 1))
        or not np.array_equal(regions, np.where(layer < 0, SOLID, FLUID))
    ):
        raise ValueError("invalid CAD LayerID or region assignment")
    fluid = regions[analysis.owners] == FLUID
    faces = analysis.faces[fluid]
    physical = tags[fluid]
    interface = analysis.neighbors[fluid] >= 0
    if not np.array_equal(interface, physical == WALL):
        raise ValueError("invalid CAD layer interface tag")
    wall = faces[interface]
    nodes = np.unique(wall)
    n = len(nodes)
    if not n or not np.array_equal(nodes, np.arange(n)) or (count + 1) * n > len(points):
        raise ValueError("invalid CAD layer node layout")
    planes, edges = port_geometry(points, faces, physical, nodes)
    rims, rim_tags = _rim_edges(edges)
    directions = _directions(points, wall, nodes, planes, smooth, "angle")
    boundary = dict(
        zip(map(tuple, np.sort(faces[~interface], axis=1).tolist()), physical[~interface])
    )
    # File convention: wall, core contact, free nodes, then intermediate shells.
    middle = len(points) - (count - 1) * n
    column_nodes = np.r_[0 : 2 * n, middle : len(points)]
    for region, expected in ((-1, nodes), (0, nodes + n)):
        if not np.array_equal(np.intersect1d(cells[layer == region], column_nodes), expected):
            raise ValueError("invalid CAD core or solid layer contact")
    start = nodes
    measurements = []
    for level, depth in enumerate(offsets[1:], 1):
        end = nodes + n if level == count else nodes + middle + (level - 1) * n
        target = points[nodes] - depth * directions
        error = np.linalg.norm(points[end] - target, axis=1)
        height = depth - offsets[level - 1]
        if np.max(error) > 1.0e-7 * offsets[1]:
            raise ValueError("CAD layer node left the prescribed offset")
        block, strip = _band(wall, rims, start, end)
        if not np.array_equal(_canonical(cells[layer == level]), _canonical(block)):
            raise ValueError("CAD layer tetrahedra do not match the interface")
        if any(
            boundary.get(tuple(face)) != tag
            for face, tag in zip(np.sort(strip, axis=1).tolist(), np.tile(rim_tags, 2))
        ):
            raise ValueError("CAD layer port strip tag mismatch")
        lengths = np.linalg.norm(points[end] - points[start], axis=1)
        measurements.append(
            dict(
                layer_id=level,
                tetrahedra=len(block),
                target_height_m=float(height),
                min_height_m=float(lengths.min()),
                max_height_m=float(lengths.max()),
                max_offset_error_m=float(error.max()),
                min_mean_ratio=float(analysis.mean_ratio[layer == level].min()),
            )
        )
        start = end
    return dict(
        algorithm="delaunay",
        layers=count,
        columns=n,
        triangles_per_shell=len(wall),
        first_height_m=float(offsets[1]),
        growth=geom["boundary_layer"].get("growth", 1.0),
        total_thickness_m=float(offsets[-1]),
        smoothing_iterations=smooth,
        core_tetrahedra=int((layer == 0).sum()),
        solid_tetrahedra=int((layer == -1).sum()),
        measurements=measurements,
    )
