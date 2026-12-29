"""Remesh a labelled lumen, construct optional layers and fill the core independently."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .collision import check_intersections
from .layers import fractions, thickness_spec, thickness_values
from .schema import EXTERIOR, FLUID, SOLID, WALL, is_outlet, keys, number
from .surface_prep import prepare


def normals(points, triangles):
    a, b, c = points[triangles.T]
    return np.cross(b - a, c - a)


def _areas(points, triangles, tags):
    area = 0.5 * np.linalg.norm(normals(points, triangles), axis=1)
    return {int(t): area[tags == t].sum() for t in np.unique(tags)}


def _boundary(faces, markers):
    return {tuple(row): int(tag) for row, tag in zip(np.sort(faces, axis=1).tolist(), markers)}


def _directions(points, wall, nodes, planes, iterations, weighting="area"):
    """Diffuse unit displacement directions while keeping rims tangent to each cap."""
    vectors = np.zeros_like(points)
    n = normals(points, wall)
    if weighting == "area":
        for column in wall.T:
            np.add.at(vectors, column, n)
    elif weighting == "angle":
        length = np.linalg.norm(n, axis=1)
        if np.any(length <= 0) or not np.isfinite(length).all():
            raise ValueError("degenerate triangle in wall normal calculation")
        unit = n / length[:, None]
        for i in range(3):
            a = points[wall[:, (i + 1) % 3]] - points[wall[:, i]]
            b = points[wall[:, (i + 2) % 3]] - points[wall[:, i]]
            angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.einsum("ij,ij->i", a, b))
            np.add.at(vectors, wall[:, i], angle[:, None] * unit)
    else:
        raise ValueError("wall.normal_weighting must be area or angle")

    def normalize():
        for rim, normal in planes:
            vectors[rim] -= (vectors[rim] @ normal)[:, None] * normal
        lengths = np.linalg.norm(vectors[nodes], axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("undefined wall normal")
        vectors[nodes] /= lengths[:, None]

    normalize()
    if iterations:
        edges = np.column_stack((wall.ravel(), wall[:, [1, 2, 0]].ravel()))
        a, b = np.unique(np.sort(edges, axis=1), axis=0).T
        degree = np.bincount(np.r_[a, b], minlength=len(points))
        for _ in range(iterations):
            sums = np.zeros_like(vectors)
            np.add.at(sums, a, vectors[b])
            np.add.at(sums, b, vectors[a])
            vectors[nodes] += sums[nodes] / degree[nodes, None]
            normalize()
    return vectors[nodes]


def _extrude(points, tets, faces, tags, thickness, layers, smoothing_iterations=0, growth=1,
             normal_weighting="area", reference=None):
    """Use one global diagonal rule for the triangular prisms on the lumen wall."""
    from .quality import analyze

    # Backend facets do not promise outward winding. Reconstruct it from the tets.
    surface = analyze(points, tets, np.full(len(tets), FLUID)).faces
    lookup = _boundary(faces, tags)
    try:
        labels = np.array([lookup[tuple(row)] for row in np.sort(surface, axis=1).tolist()])
    except KeyError as exc:
        raise ValueError("mesher returned an unmarked exterior triangle") from exc
    if len(surface) != len(lookup):
        raise ValueError("mesher returned extra boundary triangles")
    if 1 not in labels or not any(is_outlet(t) for t in np.unique(labels)):
        raise ValueError("wall extrusion needs a marked inlet and at least one outlet")
    wall = surface[labels == WALL]
    if not len(wall):
        raise ValueError("wall tag 3 is missing")
    nodes = np.unique(wall)
    planes = []
    edge_tags = defaultdict(list)
    for tag in np.unique(labels[labels != WALL]):
        cap = surface[labels == tag]
        rim = np.intersect1d(cap, nodes)
        normal = normals(points, cap).sum(axis=0)
        if not len(rim) or not np.linalg.norm(normal):
            raise ValueError(f"port {tag} must meet the lumen wall")
        normal /= np.linalg.norm(normal)
        coords = points[np.unique(cap)]
        if np.ptp(coords @ normal) > 2e-5 * np.linalg.norm(np.ptp(coords, axis=0)):
            raise ValueError(f"port {tag} must be planar for wall extrusion")
        if any(np.intersect1d(rim, other).size for other, _ in planes):
            raise ValueError("distinct ports must not share rim nodes")
        planes.append((rim, normal))
        for a, b, c in cap.tolist():
            for u, v in ((a, b), (b, c), (c, a)):
                edge_tags[min(u, v), max(u, v)].append(int(tag))

    if reference is None:
        direction = _directions(points, wall, nodes, planes, smoothing_iterations, normal_weighting)
    else:
        from .wall_reference import reference_directions

        direction = reference_directions(reference, points, nodes, planes,
                                         smoothing_iterations, normal_weighting)
    distances = thickness_values(thickness, points[nodes])
    spacing = fractions(layers, growth)
    shells = []
    positions = [points]
    blocks = [tets]
    boundary = _boundary(surface[labels != WALL], labels[labels != WALL])
    rims = {
        e: 11 if tags_at_edge[0] == 1 else 12
        for e, tags_at_edge in edge_tags.items()
        if len(tags_at_edge) == 1
    }
    if any(len(set(ids)) > 1 for ids in edge_tags.values()):
        raise ValueError("adjacent ports must be separated by wall triangles")
    a, b, c = wall.T
    reverse = (a > b) ^ (b > c) ^ (a > c)
    lower = np.arange(len(points))
    base = np.sort(wall, axis=1)
    for layer in range(layers):
        shells.append(lower[wall])
        positions.append(points[nodes] + (distances * spacing[layer + 1])[:, None] * direction)
        upper = np.full(len(points), -1)
        upper[nodes] = len(points) + layer * len(nodes) + np.arange(len(nodes))
        a, b, c = lower[base].T
        u, v, w = upper[base].T
        cells = np.column_stack((a, b, c, w, a, v, b, w, a, u, v, w)).reshape(-1, 3, 4)
        # Correct only for the original face permutation. Never hide a folded prism.
        cells[reverse] = cells[reverse][:, :, [1, 0, 2, 3]]
        blocks.append(cells.reshape(-1, 4))
        for (i, j), tag in rims.items():
            if upper[i] < 0 or upper[j] < 0:
                raise ValueError("port rim does not lie on the wall")
            boundary[lower[i], lower[j], upper[j]] = tag
            boundary[lower[i], upper[i], upper[j]] = tag
        lower = upper
    boundary.update(_boundary(lower[wall], np.full(len(wall), EXTERIOR)))
    cells = np.vstack(blocks)
    regions = np.full(len(cells), SOLID)
    regions[: len(tets)] = FLUID
    xyz = np.vstack(positions)
    # Include every intermediate layer, end annulus, port and the fluid interface.
    combined = np.vstack([*shells, np.asarray(list(boundary), dtype=np.int64)])
    check_intersections(xyz, combined, context="extruded wall")
    a, b, c, d = xyz[cells[len(tets) :].T]
    signed = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))
    if np.any(signed <= 0):
        layer, face = divmod(int(signed.argmin()) // 3, len(wall))
        raise ValueError(
            f"folded wall prism at layer {layer + 1}, wall triangle {face}. "
            "Adjust wall.smoothing_iterations or the requested thickness."
        )
    return xyz, cells, regions, boundary


def _tetgen(points, faces, tags, config, *, preserve_boundary=False):
    max_volume = number(config["max_volume"], "max_volume")
    ratio = number(config.get("min_ratio", 2.0), "min_ratio")
    if ratio < 1.1:
        raise ValueError("TetGen radius-edge min_ratio must be >= 1.1")
    try:
        import tetgen
    except ImportError as exc:
        raise ValueError("install eonmesh[surface] to use the TetGen backend") from exc
    geom = tetgen.TetGen(points, faces.astype(np.int32), tags.astype(np.int32))
    xyz, cells, _, markers = geom.tetrahedralize(
        order=1, fixedvolume=True, maxvolume=max_volume, minratio=ratio, nomergefacet=True,
        nobisect=preserve_boundary
    )
    return xyz, cells, geom.trifaces, markers


def _validate_fill(expected, expected_volume, xyz, cells, exterior, markers):
    if len(markers) != len(exterior) or np.any(markers <= 0):
        raise ValueError("mesher did not preserve face markers")
    actual = _areas(xyz, exterior, markers)
    if expected.keys() != actual.keys() or any(
        not np.isclose(actual[k], expected[k], rtol=1e-6, atol=0) for k in expected
    ):
        raise ValueError("tagged boundary area changed during tetrahedralization")
    a, b, c, d = xyz[cells.T]
    measured = np.einsum("ij,ij->", b - a, np.cross(c - a, d - a)) / 6
    if not np.isclose(measured, expected_volume, rtol=1e-6, atol=0):
        raise ValueError("tetrahedra do not fill the input lumen volume")


@dataclass(frozen=True)
class PreparedSurface:
    """Closed triangles in input units. Retain the source for reference wall normals."""

    points: np.ndarray
    faces: np.ndarray
    tags: np.ndarray
    original: tuple
    report: dict


def prepare_surface(config, path):
    """Prepare a reusable, labelled surface without invoking any volume mesher."""
    report = {}
    if "wrapper" in config:
        from .surface_wrap import wrap

        original, report["wrapper"] = wrap(path, config)
    else:
        original = prepare(
            path, config.get("ports", []), config.get("face_data"), config.get("face_map"),
            kernel=config.get("kernel", "python"),
        )
    points, faces, tags = original
    check_intersections(points, faces, context="input lumen")
    report["input_triangles"] = len(faces)
    if "surface_size" in config:
        from .surface_size import refine

        points, faces, tags, h = refine(points, faces, tags, config["surface_size"], report=report)
        check_intersections(points, faces, context="refined input lumen")
        report.update(refined_triangles=len(faces), target_size_range=[float(h.min()), float(h.max())])
    if "port_sizing" in config:
        from .port_sizing import refine

        points, faces, tags, ports = refine(points, faces, tags, config["port_sizing"])
        check_intersections(points, faces, context="resized ports")
        report.update(ports)
    if "wrapper" in config:
        from .surface_wrap import _probes
        from .surface_wrap import settings as wrapper_settings

        report["wrapper"]["final_channels"] = _probes(
            points, faces, wrapper_settings(config["wrapper"]))
    report.update(surface_triangles=len(faces), wall_triangles=int(np.count_nonzero(tags == WALL)))
    return PreparedSurface(points, faces, tags, original, report)


def fill_core(points, faces, tags, config, *, locked=True, report=None):
    """Tetrahedralize a closed front independently from surface and layer construction."""
    backend = config.get("backend", "tetgen")
    if "front_points" in config:
        if backend != "tetgen" or not locked:
            raise ValueError("front_points requires a locked TetGen front")
        from .surface_front import generate as generate_seeds

        seeds, _, evidence = generate_seeds(points, faces, tags, config["front_points"])
        fill = _tetgen(np.vstack((points, seeds)), faces, tags, config, preserve_boundary=True)
        validate_core(points, faces, tags, fill)
        used = set(map(tuple, fill[0][np.unique(fill[1])].tolist()))
        if any(tuple(v) not in used for v in seeds.tolist()):
            raise ValueError("TetGen changed or discarded an advancing point")
        if report is not None:
            report["front_points"] = evidence
        return fill
    if backend == "tetgen":
        return _tetgen(points, faces, tags, config, preserve_boundary=locked)
    if backend == "pdel3d":
        from .surface_pdel import mesh_plc
    elif backend == "netgen" and not locked:
        from .ng import mesh_plc
    else:
        raise ValueError("a constrained surface requires tetgen or pdel3d")
    return mesh_plc(points, faces, tags, config)


def validate_core(points, faces, tags, fill):
    """Match both the mesher's boundary and the actual Tet4 skin to the locked front."""
    from .domains import label_faces
    from .quality import analyze

    xyz, tets, backend_faces, markers = fill
    a = analyze(xyz, tets, np.full(len(tets), FLUID))
    lookup = {tuple(p): i for i, p in enumerate(xyz)}
    try:
        mapping = np.array([lookup[tuple(p)] for p in points])
    except KeyError as exc:
        raise ValueError("mesher changed a constrained core vertex") from exc
    if len(np.unique(mapping)) != len(points):
        raise ValueError("mesher merged core vertices")
    expected = _boundary(mapping[faces], tags)
    labels = label_faces(a, expected)
    if len(backend_faces) != len(faces) or _boundary(backend_faces, markers) != expected:
        raise ValueError("mesher changed constrained core boundary labels or facets")
    return a, labels, mapping


def generate(config, scale, path, *, report=None):
    backend = config.get("backend", "tetgen")
    if not isinstance(config.get("surface_size", {}), dict):
        raise ValueError("surface_size must be a JSON object")
    constrained_size = "wrapper" in config or bool({"centerline", "proximity", "flip_passes", "remesh"} & config.get("surface_size", {}).keys())
    common = ("kernel", "wrapper", "core_improve", "ports", "face_data", "face_map", "wall", "backend", "boundary_layer",
              "surface_size", "port_sizing", "surface_fidelity")
    if backend == "tetgen":
        keys(config, ("type", "path", "max_volume"), (*common, "min_ratio", "front_points"))
    elif backend == "pdel3d":
        keys(config, ("type", "path", "size"), (*common, "threads"))
        number(config["size"], "size")
    elif backend == "netgen":
        keys(config, ("type", "path", "size"), common)
        number(config["size"], "size")
        if "port_sizing" in config or constrained_size:
            raise ValueError("locked surface sizing requires tetgen or pdel3d")
    else:
        raise ValueError("surface backend must be tetgen, pdel3d or netgen")

    if "surface_fidelity" in config:
        from .surface_fidelity import settings as fidelity_settings

        fidelity_settings(config["surface_fidelity"], scale)
    if "boundary_layer" in config:
        from .surface_layers import settings

        if backend == "netgen":
            raise ValueError("fluid boundary layers require constrained TetGen or pdel3d")
        settings(config["boundary_layer"])
    wall = config.get("wall")
    if "wall" in config:
        keys(wall, ("thickness", "layers"), ("smoothing_iterations", "growth", "normal_weighting", "normal_source"))
        normal_source = wall.get("normal_source", "mesher")
        if normal_source not in ("mesher", "reference"):
            raise ValueError("wall.normal_source must be mesher or reference")
        weighting = wall.get("normal_weighting", "area")
        if weighting not in ("area", "angle"):
            raise ValueError("wall.normal_weighting must be area or angle")
        thickness = thickness_spec(wall["thickness"])
        growth = wall.get("growth", 1)
        layers = wall["layers"]
        smoothing = wall.get("smoothing_iterations", 0)
        fractions(layers, growth)
        if type(smoothing) is not int or not 0 <= smoothing <= 100:
            raise ValueError("wall.smoothing_iterations must be an integer in [0, 100]")

    if "core_improve" in config:
        from .tet_improve_kernel import settings as improve_settings

        improve_settings(config["core_improve"])
    prepared = prepare_surface(config, path)
    points, faces, tags = prepared.points, prepared.faces, prepared.tags
    expected = _areas(points, faces, tags)
    # Compute the independent oriented volume before passing arrays to a backend.
    a, b, c = (points - points[0])[faces.T]
    expected_volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    def optimize_core(fill):
        if "core_improve" not in config:
            return fill
        from .domains import label_faces
        from .quality import analyze
        from .tet_improve_kernel import improve

        p, t, skin, mark = fill
        reg = np.full(len(t), FLUID)
        tags = label_faces(analyze(p, t, reg), _boundary(skin, mark))
        (p, t, _, result, tags), evidence = improve(p, t, reg, tags, config["core_improve"])
        if report is not None:
            report["core_improve"] = evidence
        return p, t, result.faces, tags

    front = layout = None
    if "adaptive_front" in config.get("boundary_layer", {}):
        from . import adaptive_front

        locked = True
        front = adaptive_front.advance(points, faces, tags, config["boundary_layer"], scale)
        _, plc = front.plc()
        core = optimize_core(fill_core(*plc, config,report=report))
        xyz, cells, exterior, markers, layout = adaptive_front.assemble((points, faces, tags), front, core)
    else:
        if "boundary_layer" in config:
            from .surface_layers import assemble, prepare_layers

            front = prepare_layers(points, faces, tags, config, scale=scale)
        locked = (front is not None or "port_sizing" in config or "front_points" in config or backend == "pdel3d"
                  or constrained_size)
        core = optimize_core(fill_core(front.inner if front else points, faces, tags, config, locked=locked,report=report))
        if front is not None:
            xyz, cells, exterior, markers, layout = assemble(front, core)
        else:
            xyz, cells, exterior, markers = core
            if locked:
                validate_core(points, faces, tags, core)
    if report is not None:
        report.update(prepared.report, backend=backend, locked=locked, core_tetrahedra=len(core[1]),
                      fluid_wedges=len(layout["wedges"]) if layout is not None else 0)
    _validate_fill(expected, expected_volume, xyz, cells, exterior, markers)
    if wall is not None:
        xyz, cells, regions, boundary = _extrude(
            xyz, cells, exterior, markers, thickness, layers, smoothing, growth, weighting,
            prepared.original if normal_source == "reference" else None
        )
    else:
        regions = np.full(len(cells), FLUID)
        boundary = _boundary(exterior, markers)
    result = (xyz * scale, cells, regions, boundary)
    return (*result, layout) if layout is not None else result
