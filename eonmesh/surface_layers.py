"""Inward fluid prismatic layers with a constrained tetrahedral core."""
from collections import defaultdict

import numpy as np

from .collision import check_intersections
from .config import WALL, keys
from .layer_thickness import enabled, settings as thickness_settings, wall_targets
from .domains import label_faces
from .layers import fractions
from .quality import analyze


def settings(config):
    keys(config, ("thickness", "layers"), ("growth", "smoothing_iterations", "max_neighbor_ratio", "clearance_guard", "feedback_guard"))
    thickness, _ = thickness_settings(config)
    f = fractions(config["layers"], config.get("growth", 1))
    smoothing = config.get("smoothing_iterations", 0)
    if type(smoothing) is not int or not 0 <= smoothing <= 100:
        raise ValueError("boundary_layer smoothing_iterations must be in [0,100]")
    return thickness, f, smoothing


def port_geometry(points, faces, tags, nodes):
    """Shared original planar-port and rim constraints for generation and replay."""
    from .surface import normals

    planes, edge_tags = [], defaultdict(list)
    for tag in np.unique(tags[tags != WALL]):
        cap = faces[tags == tag]
        rim = np.intersect1d(cap, nodes)
        normal = normals(points, cap).sum(axis=0)
        if not len(rim) or not np.linalg.norm(normal):
            raise ValueError("boundary layer port does not meet wall")
        normal /= np.linalg.norm(normal)
        xyz = points[np.unique(cap)]
        if np.ptp(xyz @ normal) > 2e-5 * np.linalg.norm(np.ptp(xyz, axis=0)):
            raise ValueError("boundary layer requires planar ports")
        if any(np.intersect1d(rim, other).size for other, _ in planes):
            raise ValueError("boundary layer ports share rim nodes")
        planes.append((rim, normal))
        for a, b, c in cap.tolist():
            for u, v in ((a, b), (b, c), (c, a)):
                edge_tags[tuple(sorted((u, v)))].append(int(tag))
    if not planes:
        raise ValueError("boundary layer requires explicit planar ports")
    return planes, edge_tags


def generate(points, faces, tags, config, *, scale=1.):
    from .surface import _directions, _tetgen, normals

    thickness, f, smoothing = settings(config["boundary_layer"])
    wall = faces[tags == WALL]
    if not len(wall):
        raise ValueError("boundary layer needs wall tag 3")
    nodes = np.unique(wall)
    if enabled(config["boundary_layer"]):
        _, distances, _ = wall_targets(points*scale, wall, config["boundary_layer"], scale)
    else:
        distances = np.full(len(nodes), thickness)
    planes, edge_tags = port_geometry(points, faces, tags, nodes)
    native = config.get("kernel") == "native"
    if native:
        from _eonmesh import split_layer, wall_normals

        rims = np.concatenate([rim for rim, _ in planes])
        constraints = np.vstack([np.tile(normal, (len(rim), 1)) for rim, normal in planes])
        direction = wall_normals(points, wall, nodes, rims, constraints, smoothing)
    else:
        direction = _directions(points, wall, nodes, planes, smoothing)
    feedback = None
    policy = config["boundary_layer"]
    if "feedback_guard" in policy:
        from .layer_feedback import repair_core
        from .layer_feedback_bundle import inputs

        _, inward, requested, initial, controls, _, _ = inputs(
            points, faces, tags, policy, scale, outward=direction)
        feedback = repair_core(points, faces, tags, inward, requested, controls, initial=initial)
        inner = feedback.inner
    else:
        if "clearance_guard" in config["boundary_layer"]:
            from .layer_clearance import limit
    
            policy = config["boundary_layer"]
            _, ratio = thickness_settings(policy)
            distances, _ = limit(points*scale/scale, wall, nodes, -direction, distances,
                                 policy["clearance_guard"], max_neighbor_ratio=ratio)
        inner = points.copy()
        inner[nodes] -= distances[:, None] * direction
    check_intersections(inner, faces, context="inward layer core")
    if np.any(np.einsum("ij,ij->i", normals(inner, faces), normals(points, faces)) <= 0):
        raise ValueError("inward layer core reversed a surface triangle")

    xyz, tets, backend_faces, markers = _tetgen(inner, faces, tags, config, preserve_boundary=True)
    a = analyze(xyz, tets, np.full(len(tets), 10))
    lookup = {tuple(p): i for i, p in enumerate(xyz)}
    try:
        mapping = np.array([lookup[tuple(p)] for p in inner])
    except KeyError as exc:
        raise ValueError("TetGen changed a constrained core vertex") from exc
    if len(np.unique(mapping)) != len(inner):
        raise ValueError("TetGen merged core vertices")
    expected = {tuple(sorted(row)): int(tag) for row, tag in zip(mapping[faces], tags)}
    labels = label_faces(a, expected)
    backend = {tuple(sorted(row)): int(tag) for row, tag in zip(backend_faces, markers) if tag > 0}
    if backend != expected:
        raise ValueError("TetGen changed constrained core boundary labels or facets")

    wall = a.faces[labels == WALL]
    nodes_core = np.unique(wall)
    if not np.array_equal(nodes_core, np.sort(mapping[nodes])):
        raise ValueError("core wall nodes changed")
    original = np.full(len(xyz), -1, dtype=int)
    original[mapping] = np.arange(len(points))
    outer = points[original[nodes_core]]
    displacement = outer - xyz[nodes_core]
    rims = {}
    for edge, markers in edge_tags.items():
        if len(markers) == 1:
            i, j = sorted(mapping[list(edge)])
            rims[(i, j)] = markers[0]
        elif len(set(markers)) != 1:
            raise ValueError("distinct ports share boundary edge")
    boundary = {tuple(sorted(row)): int(tag) for row, tag in
                zip(a.faces[labels != WALL], labels[labels != WALL])}
    if not native:
        base = np.sort(wall, axis=1)
        i, j, k = wall.T
        reverse = (i > j) ^ (j > k) ^ (i > k)
    positions, blocks, wedges, split_ids, shells = [xyz], [tets], [], [], []
    lower = np.arange(len(xyz))
    first_cell = len(tets)
    for step, remaining in enumerate(f[-2::-1]):
        shells.append(lower[wall])
        new = outer.copy() if remaining == 0 else outer - remaining * displacement
        positions.append(new)
        upper = np.full(len(xyz), -1, dtype=int)
        upper[nodes_core] = len(xyz) + step * len(nodes_core) + np.arange(len(nodes_core))
        if native:
            prism, cells = split_layer(wall, lower, upper)
        else:
            aa, bb, cc = lower[base].T
            u, v, w = upper[base].T
            if min(u.min(), v.min(), w.min()) < 0:
                raise ValueError("missing upper layer node")
            prism = np.column_stack((aa, bb, cc, u, v, w))
            cells = np.column_stack((aa, bb, cc, w, aa, v, bb, w, aa, u, v, w)).reshape(-1, 3, 4)
            prism[reverse] = prism[reverse][:, [1, 0, 2, 4, 3, 5]]
            cells[reverse] = cells[reverse][:, :, [1, 0, 2, 3]]
        wedges.append(prism)
        split_ids.append(np.arange(first_cell, first_cell + 3 * len(prism)).reshape(-1, 3))
        first_cell += 3 * len(prism)
        blocks.append(cells.reshape(-1, 4))
        for (i, j), tag in rims.items():
            if upper[i] < 0 or upper[j] < 0:
                raise ValueError("port rim does not lie on layer wall")
            for tri in ((lower[i], lower[j], upper[j]), (lower[i], upper[i], upper[j])):
                boundary[tuple(sorted(tri))] = tag
        lower = upper
    boundary.update({tuple(sorted(row)): WALL for row in lower[wall]})
    xyz, cells = np.vstack(positions), np.vstack(blocks)
    result = analyze(xyz, cells, np.full(len(cells), 10))
    labels = label_faces(result, boundary)
    check_intersections(xyz, np.vstack([*shells, result.faces]), context="fluid prismatic layers")
    from .layer_columns import audit_columns

    wedge_cells = np.vstack(wedges)
    layout = {"wedges": wedge_cells, "tetra_ids": np.vstack(split_ids)}
    if feedback is not None:
        from .layer_feedback_bundle import pack, column_targets

        outer_ids = mapping.copy()
        outer_ids[nodes] = lower[mapping[nodes]]
        targets = column_targets(xyz, wedge_cells, policy["layers"], outer_ids[nodes],
                                 mapping[nodes], feedback.thickness)
        audit_columns(xyz, wedge_cells, layers=policy["layers"],
                      growth=policy.get("growth", 1), thickness=targets)
        layout.update(pack(points, faces, tags, mapping, outer_ids, feedback))
    elif enabled(policy):
        from .layer_thickness import audit

        audit(xyz*scale, result.faces[labels == WALL], wedge_cells, policy, scale)
    else:
        audit_columns(xyz, wedge_cells, layers=policy["layers"],
                      growth=policy.get("growth", 1), thickness=thickness)
    return xyz, cells, result.faces, labels, layout
