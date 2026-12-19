"""Layered Tet4 meshing of a pair of conforming CAD volumes.

Only discretize the CAD surfaces first. Build the solid and core as two
constrained Delaunay volumes and insert the prescribed interface columns.
"""

import numpy as np

from . import cad_patches, cad_plan
from .collision import check_intersections
from .schema import FLUID, SOLID, WALL
from .quality import _metrics
from .surface import _directions, normals
from .surface_layers import port_geometry


def enabled(geom):
    return geom.get("type") == "cad" and "boundary_layer" in geom


def settings(geom):
    layer = geom["boundary_layer"]
    profiles = cad_patches.profiles(geom)
    if any(name in geom for name in ("near_wall", "surface_slip")):
        raise ValueError("CAD boundary_layer cannot be combined with near_wall or surface_slip")
    if geom.get("algorithm", "delaunay") != "delaunay" or geom.get("kernel", "python") != "python":
        raise ValueError("CAD boundary_layer requires Delaunay and the Python kernel")
    smooth = layer.get("smoothing_iterations", 4)
    if type(smooth) is not int or not 0 <= smooth <= 100:
        raise ValueError("smoothing_iterations must be in [0,100]")
    return profiles, smooth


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
    entities = []
    for _, entity in model.getEntities(2):
        types, _, nodes = mesh.getElements(2, entity)
        if list(types) != [2]:
            raise ValueError("expected CAD surface triangles")
        idx = np.searchsorted(ids, nodes[0])
        if np.any(idx >= len(ids)) or not np.array_equal(ids[idx], nodes[0]):
            raise ValueError("CAD surface has an unknown vertex")
        faces.append(idx.reshape(-1, 3))
        tags.append(np.full(len(faces[-1]), exterior.get(entity, WALL)))
        entities.append(np.full(len(faces[-1]), entity))
    return points, np.vstack(faces), np.concatenate(tags), np.concatenate(entities)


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


def _fill(points, core, solid, options, balls, common=None):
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
        used = np.zeros(len(points), bool)

        def surface(tri):
            face = model.addDiscreteEntity(2)
            ids = np.unique(tri)
            ids = ids[~used[ids]]
            if len(ids):
                model.mesh.addNodes(2, face, ids + 1, points[ids].ravel())
                used[ids] = True
            model.mesh.addElementsByType(face, 2, [], (tri + 1).ravel())
            return face

        shared = [surface(common)] if common is not None and len(common) else []
        for label, tri in ((FLUID, core), (SOLID, solid)):
            loop = model.geo.addSurfaceLoop([surface(tri), *shared])
            volumes[model.geo.addVolume([loop])] = label
        model.geo.synchronize()
        if len(model.mesh.getElements(3)[0]):
            raise ValueError("unexpected preexisting volume mesh")
        model.mesh.generate(3)
        xyz, tets, regions, _ = cad._extract(model.mesh, volumes, {}, 1.0)
    if not np.array_equal(xyz[: len(points)], points):
        raise ValueError("Delaunay changed prescribed layer nodes")
    return xyz, tets, regions


def generate(data, config, scale, options, balls, changes=(), report=None):
    profiles, smooth = settings(config)
    points, tri, tags, entities = data
    fluid = (tags == 1) | (tags == 2) | (tags == WALL) | (tags >= 100)
    faces = _oriented(points, tri[fluid])
    ftag = tags[fluid]
    caps = faces[ftag != WALL]
    wall = faces[ftag == WALL]
    solid_mask = (~fluid) | (tags == WALL)
    solid = _oriented(points, tri[solid_mask])
    nodes = np.unique(wall)
    planes, edges = port_geometry(points, faces, ftag, nodes)
    rims, rim_tags = _rim_edges(edges)
    directions = _directions(points, wall, nodes, planes, smooth, "angle")

    # File order: interface, active column tips, shell vertices, free volume
    # nodes and finally intermediate column nodes in increasing layer order.
    n = len(nodes)
    upper = np.full(len(points), -1, dtype=np.int64)
    upper[nodes] = np.arange(n)
    ids = entities[tags == WALL]
    wall = upper[wall]
    rims = upper[rims]
    plan = cad_patches.plan(
        points[nodes], wall, ids, profiles, config["boundary_layer"].get("max_layer_tetrahedra")
    )
    active = plan.zone > 0
    displaced = np.zeros_like(points)
    displaced[nodes] = -directions * plan.depths[:, None]
    if np.any(displaced[np.unique(caps)]):
        _move_ports(points, caps, nodes, displaced)
    rest = np.setdiff1d(solid, nodes)
    other = np.setdiff1d(faces, nodes)
    lower = np.full_like(upper, -1)
    lower[nodes] = plan.top
    offset = n + int(active.sum())
    upper[rest] = offset + np.arange(len(rest))
    lower[other] = offset + len(rest) + np.arange(len(other))
    tips = nodes[active]
    xyz = np.vstack(
        (
            points[nodes],
            points[tips] + displaced[tips],
            points[rest],
            points[other] + displaced[other],
        )
    )
    if np.any(np.einsum("ij,ij->i", normals(xyz, lower[faces]), normals(points, faces)) <= 0):
        raise ValueError("CAD inward offset reversed a face, reduce the layer thickness")
    boundary_faces = [upper[tri[~fluid]], lower[caps]]
    boundary_tags = [tags[~fluid], ftag[ftag != WALL]]
    extra = []
    blocks = []
    patches = []
    shells = [upper[solid], lower[caps]]
    reserved = len(xyz)
    for level, start, end, moving, distance in plan.steps(reserved):
        if len(moving):
            extra.append(points[nodes[moving]] - directions[moving] * distance[moving, None])
        cells, owners, strip, keep, changed = cad_patches.band(wall, rims, start, end, plan.zone)
        blocks.append(cells)
        patches.append(owners)
        boundary_faces.append(strip)
        boundary_tags.append(np.tile(rim_tags, 2)[keep])
        shells.extend([end[wall[changed]], strip])
    test = np.vstack([xyz, *extra])
    for block in blocks:
        _metrics(test, block)
    check_intersections(test, np.vstack(shells), context="CAD boundary layers")

    # Unlayered triangles belong to both closed shells exactly once.
    shared = ~active[wall].any(axis=1)
    omit = np.zeros(len(solid), bool)
    omit[tags[solid_mask] == WALL] = shared
    core = np.vstack([lower[caps], plan.top[wall[~shared]]])
    report = {} if report is None else report
    cad_plan.record(report, changes, upper)
    xyz, tets, regions = cad_plan.fill(
        xyz,
        core,
        upper[solid[~omit]],
        options,
        balls,
        wall[shared],
        config,
        sum(map(len, blocks)),
        report,
    )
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
    data = (xyz * scale, np.vstack([tets, *blocks]), np.where(layer < 0, SOLID, FLUID), boundary)
    if cad_patches.local(config):
        mapping = dict(
            zip(
                map(tuple, np.sort(wall, axis=1).tolist()),
                zip(ids.tolist(), plan.selected.tolist()),
            )
        )
        patch_ids = np.concatenate([np.zeros(len(tets), dtype=np.int32), *patches])
        return (*data, (mapping, patch_ids), layer)
    return (*data, layer)


def _canonical(tets):
    rows = np.sort(tets, axis=1)
    return rows[np.lexsort(rows.T)]


def audit(geom, scale, points, cells, regions, layer, analysis, tags, fields=None, *, column_order=None):
    """Rebuild a sparse layer layout without requiring Gmsh or the input file."""
    import hashlib

    specs, smooth = settings(geom)
    interface = analysis.neighbors >= 0
    if cad_patches.local(geom):
        if fields is None:
            raise ValueError("missing CAD patch data")
        entity, selection, zones = fields
    else:
        # Legacy full-wall bundles contain only LayerID. Treat the wall as
        # one implicit patch so both formats share the same connectivity audit.
        if layer is None:
            raise ValueError("missing CAD LayerID")
        entity = selection = interface.astype(np.int32)
        zones = (layer > 0).astype(np.int32)
    for data, shape in [
        (entity, interface.shape),
        (selection, interface.shape),
        (zones, regions.shape),
        (layer, regions.shape),
    ]:
        if data is None or data.shape != shape or data.dtype.kind != "i":
            raise ValueError("invalid CAD layer labels")
    if (
        not np.array_equal(interface, tags == WALL)
        or not np.array_equal(interface, entity > 0)
        or np.any(entity[~interface])
        or np.any(selection[~interface])
        or not np.array_equal(regions, np.where(layer < 0, SOLID, FLUID))
        or np.any(zones[layer <= 0])
        or not np.array_equal(zones > 0, layer > 0)
    ):
        raise ValueError("inconsistent CAD layer interface, LayerID or physical regions")
    wall = analysis.faces[interface]
    nodes = np.unique(wall)
    n = len(nodes)
    if not n or not np.array_equal(nodes, np.arange(n)):
        raise ValueError("invalid CAD wall node layout")
    layout = cad_patches.plan(
        points[nodes] / scale,
        wall,
        entity[interface],
        specs,
        geom["boundary_layer"].get("max_layer_tetrahedra"),
    )
    count = int(layout.counts.max())
    m = int(np.count_nonzero(layout.zone))
    middle = len(points) - layout.intermediate
    if (
        not np.array_equal(layout.selected, selection[interface])
        or middle < n + m
        or set(layer) != set(range(-1, count + 1))
    ):
        raise ValueError("invalid CAD layer patch selection or LayerID")
    column_nodes = np.r_[0 : n + m, middle : len(points)]
    for region, expected in ((-1, nodes), (0, np.sort(layout.top))):
        if not np.array_equal(np.intersect1d(cells[layer == region], column_nodes), expected):
            raise ValueError("invalid CAD core or solid column contact")
    fluid = regions[analysis.owners] == FLUID
    planes, edges = port_geometry(points, analysis.faces[fluid], tags[fluid], nodes)
    rims, rim_tags = _rim_edges(edges)
    directions = _directions(points, wall, nodes, planes, smooth, "angle")
    ports = fluid & ~interface
    boundary = dict(zip(map(tuple, np.sort(analysis.faces[ports], axis=1).tolist()), tags[ports]))
    rows = []
    patches = []
    for k, (p, d) in enumerate(specs, 1):
        patches.append(
            dict(
                patch_id=k,
                columns=int((layout.zone == k).sum()),
                selected_triangles=int((layout.selected == k).sum()),
                layers=len(d) - 1,
                first_height_m=float(d[1] * scale),
                growth=p.get("growth", 1.0),
                total_thickness_m=float(d[-1] * scale),
                tetrahedra=int((zones == k).sum()),
            )
        )
    # Relabel the template indices only. Global point IDs, column stations
    # and face identities stay in the original CAD numbering.
    perm = np.arange(n)
    if column_order is not None:
        active = np.flatnonzero(layout.zone)
        if not np.array_equal(np.sort(column_order), active):
            raise ValueError("invalid CAD column order")
        perm[active] = column_order
        axis = points[active] - points[layout.top[active]]
        directions[active] = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    inverse = np.argsort(perm)
    for level, start, end, _, depth in layout.steps(middle):
        block, owners, strip, keep, _ = cad_patches.band(
            inverse[wall], inverse[rims], start[perm], end[perm], layout.zone[perm]
        )
        actual = layer == level
        if actual.sum() != len(block) or any(
            boundary.get(tuple(face)) != tag
            for face, tag in zip(np.sort(strip, axis=1).tolist(), np.tile(rim_tags, 2)[keep])
        ):
            raise ValueError("CAD layer count or port strip mismatch")
        for k, (_, d) in enumerate(specs, 1):
            if level >= len(d):
                continue
            idx = np.flatnonzero(layout.zone == k)
            target = points[idx] - scale * depth[idx, None] * directions[idx]
            error = np.linalg.norm(points[end[idx]] - target, axis=1)
            if error.max() > 1.0e-7 * scale * d[1]:
                raise ValueError("CAD layer node left the prescribed local offset")
            mask = actual & (zones == k)
            if not np.array_equal(_canonical(cells[mask]), _canonical(block[owners == k])):
                raise ValueError("CAD local tetrahedra or LayerPatchID mismatch")
            height = np.linalg.norm(points[end[idx]] - points[start[idx]], axis=1)
            rows.append(
                dict(
                    patch_id=k,
                    layer_id=level,
                    tetrahedra=int(mask.sum()),
                    target_height_m=float(scale * (d[level] - d[level - 1])),
                    min_height_m=float(height.min()),
                    max_height_m=float(height.max()),
                    max_offset_error_m=float(error.max()),
                    min_mean_ratio=float(analysis.mean_ratio[mask].min()),
                )
            )
    if fields is None:
        # Original full-wall receipts computed the differences in SI units.
        # Preserve their exact rounding when replaying an existing bundle.
        thickness = np.diff(specs[0][1] * scale)
        for row, height in zip(rows, thickness, strict=True):
            row.pop("patch_id")
            row["target_height_m"] = float(height)
        return dict(
            algorithm="delaunay",
            layers=count,
            columns=n,
            triangles_per_shell=len(wall),
            first_height_m=patches[0]["first_height_m"],
            growth=patches[0]["growth"],
            total_thickness_m=patches[0]["total_thickness_m"],
            smoothing_iterations=smooth,
            core_tetrahedra=int((layer == 0).sum()),
            solid_tetrahedra=int((layer == -1).sum()),
            measurements=rows,
        )
    touched = (layout.zone[wall] > 0).any(axis=1)
    identified = np.column_stack([np.sort(wall, axis=1), entity[interface]])
    ordered = identified[np.lexsort(identified.T)].astype("<i8")
    return dict(
        algorithm="delaunay",
        layers=count,
        columns=m,
        interface_nodes=n,
        interface_triangles=len(wall),
        unlayered_triangles=int((~touched).sum()),
        transition_triangles=int((touched & (layout.selected == 0)).sum()),
        layer_tetrahedra=int((layer > 0).sum()),
        full_coverage_tetrahedra=3 * len(wall) * count,
        smoothing_iterations=smooth,
        core_tetrahedra=int((layer == 0).sum()),
        solid_tetrahedra=int((layer == -1).sum()),
        patches=patches,
        measurements=rows,
        cad_faces_sha256=hashlib.sha256(ordered.tobytes()).hexdigest(),
    )
