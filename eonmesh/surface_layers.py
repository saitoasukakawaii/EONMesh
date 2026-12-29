"""Inward fluid prismatic layers with a constrained tetrahedral core."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .collision import check_intersections
from .connectivity import TRI_EDGES, components, incidence
from .domains import label_faces
from .layer_thickness import enabled, wall_targets
from .layer_thickness import settings as thickness_settings
from .layers import fractions
from .quality import analyze
from .schema import WALL, keys


def settings(config):
    keys(config, ("thickness", "layers"), ("growth", "smoothing_iterations", "max_neighbor_ratio",
                                         "clearance_guard", "feedback_guard", "branch_repair",
                                         "wall_spacing","adaptive_front"))
    if "adaptive_front" in config:
        from .adaptive_front import settings as adaptive_settings

        adaptive_settings(config)
    if "wall_spacing" in config:
        from .wall_spacing import settings as spacing_settings

        spacing_settings(config["wall_spacing"])
    thickness, _ = thickness_settings(config)
    f = fractions(config["layers"], config.get("growth", 1))
    smoothing = config.get("smoothing_iterations", 0)
    if type(smoothing) is not int or not 0 <= smoothing <= 100:
        raise ValueError("boundary_layer smoothing_iterations must be in [0,100]")
    return thickness, f, smoothing


def _port_patches(faces, tags):
    """Disconnected rims can share a physical tag but have different planes."""
    for tag in np.unique(tags[tags != WALL]):
        cap = faces[tags == tag]
        _, order, paired, _, counts = incidence(cap, TRI_EDGES)
        if counts.max() > 2:
            raise ValueError("nonmanifold port edge")
        face = order // 3
        part = components(len(cap), face[:-1][paired], face[1:][paired])
        if not part.any():
            yield tag, cap
        else:
            ids = np.argsort(part, kind="stable")
            for ix in np.split(ids, np.cumsum(np.bincount(part))[:-1]):
                yield tag, cap[ix]


def port_geometry(points, faces, tags, nodes):
    """Shared original planar-port and rim constraints for generation and replay."""
    from .surface import normals

    planes, edge_tags = [], defaultdict(list)
    for tag, cap in _port_patches(faces, tags):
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


@dataclass(frozen=True)
class LayerFront:
    """Inward interface and constraints needed to attach wedges after any locked fill."""

    points: np.ndarray
    faces: np.ndarray
    tags: np.ndarray
    nodes: np.ndarray
    inner: np.ndarray
    edge_tags: dict
    policy: dict
    scale: float
    native: bool
    feedback: object


def _offset(points, faces, tags, nodes, planes, config, scale, thickness, smoothing):
    from .surface import _directions

    policy = config["boundary_layer"]
    if "branch_repair" in policy:
        from .layer_branch import repair

        feedback = repair(points, faces, tags, policy, scale)
        return feedback.inner, feedback

    wall = faces[tags == WALL]
    if "insertion" in config:
        from .layer_branch import _directions as balanced

        inward, _, _ = balanced(points, wall, nodes, planes, smoothing, 1e-4,
                                config["insertion"]["balance_above_deg"])
        direction = -inward
    elif config.get("kernel") == "native":
        from _eonmesh import wall_normals

        rims = np.concatenate([rim for rim, _ in planes])
        constraints = np.vstack([np.tile(normal, (len(rim), 1)) for rim, normal in planes])
        direction = wall_normals(points, wall, nodes, rims, constraints, smoothing)
    else:
        direction = _directions(points, wall, nodes, planes, smoothing)
    if "feedback_guard" in policy:
        from .layer_feedback import repair_core
        from .layer_feedback_bundle import inputs

        _, inward, requested, initial, controls, _, _ = inputs(
            points, faces, tags, policy, scale, outward=direction)
        feedback = repair_core(points, faces, tags, inward, requested, controls, initial=initial,
                               move_caps="port_sizing" in config)
        return feedback.inner, feedback

    if enabled(policy):
        _, distances, _ = wall_targets(points * scale, wall, policy, scale)
    else:
        distances = np.full(len(nodes), thickness)
    if "clearance_guard" in policy:
        from .layer_clearance import limit

        _, ratio = thickness_settings(policy)
        distances, _ = limit(points * scale / scale, wall, nodes, -direction, distances,
                             policy["clearance_guard"], max_neighbor_ratio=ratio)
    inner = points.copy()
    inner[nodes] -= distances[:, None] * direction
    if "port_sizing" in config:
        from .port_sizing import move_interiors

        inner = move_interiors(points, inner, faces, tags)
    return inner, None


def prepare_layers(points, faces, tags, config, *, scale=1.):
    """Construct and validate the front without a tetrahedralization dependency."""
    from .surface import normals

    policy = config["boundary_layer"]
    if "adaptive_front" in policy:
        raise ValueError("use adaptive_front.advance for variable-count layers")
    thickness, _, smoothing = settings(policy)
    nodes = np.unique(faces[tags == WALL])
    if not len(nodes):
        raise ValueError("boundary layer needs wall tag 3")
    planes, edge_tags = port_geometry(points, faces, tags, nodes)
    inner, feedback = _offset(points, faces, tags, nodes, planes, config, scale, thickness, smoothing)
    check_intersections(inner, faces, context="inward layer core")
    if np.any(np.einsum("ij,ij->i", normals(inner, faces), normals(points, faces)) <= 0):
        raise ValueError("inward layer core reversed a surface triangle")
    return LayerFront(points, faces, tags, nodes, inner, edge_tags, policy, scale,
                      config.get("kernel") == "native", feedback)


def generate(points, faces, tags, config, *, scale=1.):
    """Compatibility entry point for callers with an already prepared surface."""
    from .surface import fill_core

    if "adaptive_front" in config["boundary_layer"]:
        from . import adaptive_front

        front = adaptive_front.advance(points, faces, tags, config["boundary_layer"], scale)
        _, plc = front.plc()
        return adaptive_front.assemble((points, faces, tags), front, fill_core(*plc, config))
    front = prepare_layers(points, faces, tags, config, scale=scale)
    return assemble(front, fill_core(front.inner, faces, tags, config))


def assemble(front, fill):
    """Attach and audit the prepared layers using only the returned core mesh."""
    from .surface import validate_core

    points, faces, tags, nodes = front.points, front.faces, front.tags, front.nodes
    policy, scale, native, feedback = front.policy, front.scale, front.native, front.feedback
    edge_tags = front.edge_tags
    thickness, f, _ = settings(policy)
    xyz, tets, _, _ = fill
    a, labels, mapping = validate_core(front.inner, faces, tags, fill)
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
            from _eonmesh import split_layer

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
        from .layer_feedback_bundle import column_targets, pack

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
