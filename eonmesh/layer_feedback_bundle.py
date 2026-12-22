"""Source-bound CORE-06D feedback evidence for production layer bundles."""
import json

import numpy as np

from .layer_feedback import CoreFeedback, _inner, verify_feedback
from .layer_feedback import settings as feedback_settings
from .schema import WALL, keys, number

FIELDS = frozenset(("feedback_points", "feedback_faces", "feedback_tags",
                    "feedback_core_ids", "feedback_outer_ids",
                    "feedback_thickness", "feedback_receipt"))


def controls(config, ratio):
    """Share the top-level edge-ratio bound and respect both reduction floors."""
    guard = config["feedback_guard"]
    keys(guard, (), ("shrink_factor", "min_fraction", "max_retries", "swept_shell_guard"))
    if type(guard.get("swept_shell_guard", False)) is not bool:
        raise ValueError("feedback_guard.swept_shell_guard must be boolean")
    policy = feedback_settings({**{k: v for k, v in guard.items() if k != "swept_shell_guard"},
                                "max_neighbor_ratio": ratio})
    if "clearance_guard" in config:
        from .layer_clearance import settings

        policy["min_fraction"] = max(policy["min_fraction"],
                                     settings(config["clearance_guard"])["min_fraction"])
    return policy


def _source(points, faces, tags):
    p, f, t = map(np.asarray, (points, faces, tags))
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not len(p) or len(p) > 200000 or not np.isfinite(p).all()
            or f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu"
            or not len(f) or len(f) > 1000000 or f.min() < 0 or f.max() >= len(p)
            or not np.array_equal(np.unique(f), np.arange(len(p)))
            or np.any(np.diff(np.sort(f, axis=1), axis=1) == 0)
            or len(np.unique(np.sort(f, axis=1), axis=0)) != len(f)
            or t.shape != (len(f),) or t.dtype.kind not in "iu" or np.any(t <= 0)
            or not np.any(t == WALL)):
        raise ValueError("invalid feedback source identities")
    return p.astype(float, copy=False), f, t


def inputs(points, faces, tags, config, scale, *, outward=None):
    """Reconstruct requested field, directions and optional ray caps from source."""
    from .layer_thickness import wall_targets
    from .surface import _directions
    from .surface_layers import port_geometry
    from .surface_layers import settings as layer_settings

    layer_settings(config)
    p, f, t = _source(points, faces, tags)
    scale = number(scale, "feedback coordinate scale")
    wall = f[t == WALL]
    nodes, requested, report = wall_targets(p*scale, wall, config, scale)
    policy = controls(config, report["neighbor_ratio_limit"])
    if len(f)*(policy["max_retries"]+2) > 2000000:
        raise ValueError("reference core feedback work budget exceeded")
    if outward is None:
        planes, _ = port_geometry(p, f, t, nodes)
        outward = _directions(p, wall, nodes, planes, config.get("smoothing_iterations", 0))
    inward = -np.asarray(outward)
    initial, ray_report = requested, None
    if "clearance_guard" in config:
        from .layer_clearance import limit

        initial, ray_report = limit(p*scale/scale, wall, nodes, inward, requested,
                                    config["clearance_guard"],
                                    max_neighbor_ratio=policy["max_neighbor_ratio"])
    return nodes, inward, requested, initial, policy, report, ray_report


def pack(points, faces, tags, core_ids, outer_ids, result):
    """Keep original source ordering and receipt in non-pickle NPZ arrays."""
    record = json.dumps(result.report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return dict(feedback_points=np.asarray(points).copy(),
                feedback_faces=np.asarray(faces).copy(),
                feedback_tags=np.asarray(tags).copy(),
                feedback_core_ids=np.asarray(core_ids).copy(),
                feedback_outer_ids=np.asarray(outer_ids).copy(),
                feedback_thickness=result.thickness.copy(),
                feedback_receipt=np.frombuffer(record.encode("utf-8"), dtype=np.uint8).copy())


def _mapping(raw, n, count):
    a = np.asarray(raw)
    if (a.shape != (n,) or a.dtype.kind not in "iu" or a.min() < 0
            or a.max() >= count or len(np.unique(a)) != n):
        raise ValueError("invalid feedback source-to-mesh node mapping")
    return a.astype(np.intp, copy=False)


def _oriented(f):
    """Canonical cyclic rotation without erasing winding."""
    return {tuple(row) for row in np.take_along_axis(
        f, (f.argmin(axis=1)[:, None]+np.arange(3)) % 3, axis=1).tolist()}


def column_targets(points, wedges, layers, wall_ids, core_ids, h):
    """Bind reconstructed wall-to-core columns to the retained endpoint pairs."""
    from .layer_columns import reconstruct_columns

    col = reconstruct_columns(wedges, len(points), layers)
    order = np.argsort(wall_ids)
    index = np.searchsorted(wall_ids[order], col[:, 0])
    if (len(col) != len(wall_ids) or np.any(index >= len(order))
            or not np.array_equal(wall_ids[order[index]], col[:, 0])
            or not np.array_equal(core_ids[order[index]], col[:, -1])):
        raise ValueError("feedback column endpoint identities differ")
    return h[order[index]]


def _receipt(raw):
    raw = np.asarray(raw)
    if raw.ndim != 1 or raw.dtype != np.uint8 or not 0 < len(raw) <= 16000000:
        raise ValueError("invalid feedback receipt bytes")
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate feedback receipt key")
        return obj
    def reject(_):
        raise ValueError("nonfinite feedback receipt value")
    return json.loads(raw.tobytes().decode("utf-8"), object_pairs_hook=unique, parse_constant=reject)


def verify(points, cells, regions, analysis, tags, wedges, groups, config, scale, evidence,
           *, move_caps=False):
    """Replay source feedback and bind it to the exact final Tet4/Wedge6 mesh.

    Source points are retained in recipe units so the original numerical
    operation can be replayed without lossy SI round-trips. Both mappings
    must agree with the published SI coordinates and actual core/outer
    triangles. Original normals and optional ray caps are recomputed.
    No full rejected-candidate search or TetGen generation is rerun.
    """
    from .layer_columns import audit_columns
    from .quality import analyze

    if set(evidence) != FIELDS:
        raise ValueError("invalid feedback evidence fields")
    p, f, t = _source(evidence["feedback_points"], evidence["feedback_faces"],
                      evidence["feedback_tags"])
    scale = number(scale, "feedback coordinate scale")
    c = _mapping(evidence["feedback_core_ids"], len(p), len(points))
    o = _mapping(evidence["feedback_outer_ids"], len(p), len(points))
    record = _receipt(evidence["feedback_receipt"])
    if not isinstance(record, dict):
        raise ValueError("invalid feedback receipt")
    branch = "branch_repair" in config
    if branch:
        from .layer_branch import repair
        from .layer_thickness import wall_targets

        solved = repair(p, f, t, config, scale, replay=record)
        nodes, requested, report = wall_targets(p*scale, f[t == WALL], config, scale)
        ray_report = solved.report.get("clearance_guard")
    else:
        nodes, inward, requested, initial, policy, report, ray_report = inputs(p, f, t, config, scale)
    nonwall = np.setdiff1d(np.arange(len(p)), nodes)
    if (not np.array_equal(c[nonwall], o[nonwall])
            or np.intersect1d(c, o[nodes]).size
            or not np.array_equal(points[o[nodes]], p[nodes]*scale)
            or (not (branch or move_caps) and not np.array_equal(points[o[nonwall]], p[nonwall]*scale))):
        raise ValueError("feedback original wall or fixed port coordinates differ")
    h = np.asarray(evidence["feedback_thickness"])
    if (h.shape != requested.shape or h.dtype.kind not in "iuf"
            or not np.isfinite(h).all() or np.any(h <= 0)):
        raise ValueError("invalid retained feedback thickness")
    h = h.astype(float, copy=False)
    if branch:
        if not np.array_equal(h, solved.thickness):
            raise ValueError("branch_repair thickness differs from replay")
        inner = solved.inner
    else:
        inner = _inner(p, nodes, inward, h, move_caps=move_caps, faces=f, tags=t)
    if not np.array_equal(points[c], inner*scale):
        raise ValueError("feedback retained core coordinates differ")
    # Every original source triangle must be a real boundary face of the
    # unlayered fluid core, not just a matching subset of retained vertices.
    keep = regions == 10
    keep[groups.ravel()] = False
    core = cells[keep]
    if not len(core):
        raise ValueError("feedback bundle lacks fluid core tetrahedra")
    ids, inverse = np.unique(core, return_inverse=True)
    a = analyze(points[ids], inverse.reshape(-1, 4), np.full(len(core), 10))
    core_faces = ids[a.faces]
    if len(core_faces) != len(f) or _oriented(core_faces) != _oriented(c[f]):
        raise ValueError("feedback source triangles differ from actual core boundary")
    if _oriented(o[f[t == WALL]]) != _oriented(analysis.faces[tags == WALL]):
        raise ValueError("feedback source wall triangles differ from published wall")
    published = {tuple(sorted(row)): int(tag) for row, tag in zip(analysis.faces, tags)}
    if any(published.get(tuple(sorted(row))) != int(tag)
           for row, tag in zip(c[f[t != WALL]], t[t != WALL])):
        raise ValueError("feedback source port triangles or tags differ")
    targets = column_targets(points, wedges, config["layers"], o[nodes], c[nodes], h*scale)
    column_report = audit_columns(points, wedges, layers=config["layers"],
                                  growth=config.get("growth", 1), thickness=targets)
    if branch:
        report.update(branch_repair=record, branch_replay=dict(
            retries=record["retries"], contact_witnesses_checked=True,
            final_stack_verified=True, effective_thickness_verified=True))
    else:
        result = CoreFeedback(inner, nodes, h, record)
        replay = verify_feedback(p, f, t, inward, requested, policy, result, initial=initial,
                                 move_caps=move_caps)
        report.update(feedback_guard=record, feedback_replay=replay)
    reduced = bool(np.any(h < requested*(1-1e-10)))
    report.update(column_thickness=column_report, coordinate_scale_to_m=float(scale),
                  wall_identities_verified=True, prescribed_thickness_verified=not reduced,
                  automatic_thickness_reduction=reduced, effective_thickness_verified=True,
                  source_core_boundary_verified=True, source_port_tags_verified=True)
    if ray_report is not None:
        report["clearance_guard"] = ray_report
    if branch or config["feedback_guard"].get("swept_shell_guard", False):
        from .layer_shell_audit import audit_fill, audit_shells

        fluid_boundary = regions[analysis.owners] == 10
        fluid_faces = analysis.faces[fluid_boundary]
        fluid_tags = tags[fluid_boundary]
        report["swept_shell_audit"] = audit_shells(
            points, wedges, o[f[t == WALL]], fluid_faces, layers=config["layers"])
        report["original_fill_audit"] = audit_fill(
            p*scale, f, t, points, fluid_faces, fluid_tags, analysis.volumes[regions == 10])
    return report
