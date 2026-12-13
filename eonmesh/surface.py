"""Tagged PLC meshing with TetGen and optional conforming wall extrusion."""

from collections import defaultdict

import numpy as np

from .config import EXTERIOR, FLUID, SOLID, WALL, is_outlet, keys, number
from .surface_prep import prepare


def normals(points, triangles):
    a, b, c = points[triangles.T]
    return np.cross(b - a, c - a)


def _areas(points, triangles, tags):
    area = 0.5 * np.linalg.norm(normals(points, triangles), axis=1)
    return {int(t): area[tags == t].sum() for t in np.unique(tags)}


def _boundary(faces, markers):
    return {tuple(row): int(tag) for row, tag in zip(np.sort(faces, axis=1).tolist(), markers)}


def _extrude(points, tets, faces, tags, thickness, layers):
    """Use one global diagonal rule for the triangular prisms on the lumen wall."""
    from .quality import analyze

    # TetGen facets do not promise outward winding. Reconstruct it from the tets.
    surface = analyze(points, tets, np.full(len(tets), FLUID)).faces
    lookup = _boundary(faces, tags)
    try:
        labels = np.array([lookup[tuple(row)] for row in np.sort(surface, axis=1).tolist()])
    except KeyError as exc:
        raise ValueError("TetGen returned an unmarked exterior triangle") from exc
    if len(surface) != len(lookup):
        raise ValueError("TetGen returned extra boundary triangles")
    if 1 not in labels or not any(is_outlet(t) for t in np.unique(labels)):
        raise ValueError("wall extrusion needs a marked inlet and at least one outlet")
    wall = surface[labels == WALL]
    if not len(wall):
        raise ValueError("wall tag 3 is missing")
    nodes = np.unique(wall)
    vectors = np.zeros_like(points)
    n = normals(points, wall)
    for column in wall.T:
        np.add.at(vectors, column, n)
    # Project rim displacement into the cap plane to avoid axial overhangs.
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
        vectors[rim] -= (vectors[rim] @ normal)[:, None] * normal
        for a, b, c in cap.tolist():
            for u, v in ((a, b), (b, c), (c, a)):
                edge_tags[min(u, v), max(u, v)].append(int(tag))

    lengths = np.linalg.norm(vectors[nodes], axis=1)
    if np.any(lengths <= 0):
        raise ValueError("undefined wall normal")
    direction = vectors[nodes] / lengths[:, None]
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
        positions.append(points[nodes] + (thickness * (layer + 1) / layers) * direction)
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
    return np.vstack(positions), cells, regions, boundary


def generate(config, scale, path):
    keys(
        config,
        ("type", "path", "max_volume"),
        ("ports", "face_data", "face_map", "wall", "min_ratio"),
    )
    max_volume = number(config["max_volume"], "max_volume")
    ratio = number(config.get("min_ratio", 2.0), "min_ratio")
    if ratio < 1.1:
        raise ValueError("TetGen radius-edge min_ratio must be >= 1.1")
    wall = config.get("wall")
    if "wall" in config:
        keys(wall, ("thickness", "layers"))
        thickness = number(wall["thickness"], "wall.thickness")
        layers = wall["layers"]
        if type(layers) is not int or layers < 1:
            raise ValueError("wall.layers must be a positive integer")
    try:
        import tetgen
    except ImportError as exc:
        raise ValueError("install eonmesh[surface] to use the TetGen backend") from exc
    points, faces, tags = prepare(
        path, config.get("ports", []), config.get("face_data"), config.get("face_map")
    )
    expected = _areas(points, faces, tags)
    # The oriented surface integral provides a volume check independent of TetGen.
    a, b, c = (points - points[0])[faces.T]
    expected_volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    geom = tetgen.TetGen(points, faces.astype(np.int32), tags.astype(np.int32))
    xyz, cells, _, markers = geom.tetrahedralize(
        order=1, fixedvolume=True, maxvolume=max_volume, minratio=ratio, nomergefacet=True
    )
    exterior = geom.trifaces
    if len(markers) != len(exterior) or np.any(markers <= 0):
        raise ValueError("TetGen did not preserve face markers")
    actual = _areas(xyz, exterior, markers)
    if expected.keys() != actual.keys() or any(
        not np.isclose(actual[k], expected[k], rtol=1e-6, atol=0) for k in expected
    ):
        raise ValueError("tagged boundary area changed during tetrahedralization")
    a, b, c, d = xyz[cells.T]
    measured = np.einsum("ij,ij->", b - a, np.cross(c - a, d - a)) / 6
    if not np.isclose(measured, expected_volume, rtol=1e-6, atol=0):
        raise ValueError("tetrahedra do not fill the input lumen volume")
    if wall is not None:
        xyz, cells, regions, boundary = _extrude(xyz, cells, exterior, markers, thickness, layers)
    else:
        regions = np.full(len(cells), FLUID)
        boundary = _boundary(exterior, markers)
    return xyz * scale, cells, regions, boundary
