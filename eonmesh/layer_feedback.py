"""Bounded, geometry-only repair of an inward layer core surface.

Standalone preflight for a future layer-generation integration. It never
calls TetGen or changes a production recipe or publishes a mesh bundle.
"""
from dataclasses import dataclass

import numpy as np

from .collision import TriangleContactError, check_intersections
from .layer_clearance import _propagate
from .schema import WALL, keys, number


@dataclass(frozen=True)
class CoreFeedback:
    inner: np.ndarray
    wall_nodes: np.ndarray
    thickness: np.ndarray
    report: dict


def settings(config):
    keys(config, (), ("shrink_factor", "min_fraction", "max_retries", "max_neighbor_ratio"))
    factor = number(config.get("shrink_factor", .7), "feedback shrink_factor")
    minimum = number(config.get("min_fraction", .25), "feedback min_fraction")
    ratio = number(config.get("max_neighbor_ratio", 1.5), "feedback max_neighbor_ratio")
    retries = config.get("max_retries", 8)
    if (not 0 < factor < 1 or minimum > 1 or not 1 <= ratio <= 10
            or type(retries) is not int or not 0 <= retries <= 20):
        raise ValueError("invalid core feedback controls")
    return dict(shrink_factor=factor, min_fraction=minimum,
                max_retries=retries, max_neighbor_ratio=ratio)


def _validate(points, faces, tags, inward, requested, initial, config):
    p, f, tags, d, h = map(np.asarray, (points, faces, tags, inward, requested))
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or f.ndim != 2 or f.shape[1] != 3
            or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(p)
            or np.any(np.diff(np.sort(f, axis=1), axis=1) == 0)
            or tags.shape != (len(f),) or tags.dtype.kind not in "iu" or np.any(tags <= 0)):
        raise ValueError("invalid feedback source triangle complex")
    if len(p) > 200000 or len(f)*(config["max_retries"]+2) > 2000000:
        raise ValueError("reference core feedback work budget exceeded")
    nodes = np.unique(f[tags == WALL])
    if (not len(nodes) or d.shape != (len(nodes), 3) or h.shape != (len(nodes),)
            or d.dtype.kind not in "iuf" or h.dtype.kind not in "iuf"
            or not np.isfinite(d).all() or not np.isfinite(h).all() or np.any(h <= 0)
            or not np.allclose(np.linalg.norm(d, axis=1), 1., rtol=1e-10, atol=0)):
        raise ValueError("feedback requires positive targets and sorted-wall unit directions")
    p, d, h = (a.astype(float, copy=True) for a in (p, d, h))
    current = h.copy() if initial is None else np.asarray(initial)
    if (current.shape != h.shape or current.dtype.kind not in "iuf"
            or not np.isfinite(current).all() or np.any(current <= 0)):
        raise ValueError("invalid initial feedback thickness")
    current = current.astype(float, copy=True)
    local = np.searchsorted(nodes, f[tags == WALL])
    edges = np.unique(np.sort(local[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    inverse = np.full(len(p), -1, dtype=np.intp)
    inverse[nodes] = np.arange(len(nodes))
    _check_field(current, h, edges, config)
    # Stable per-face scale, retained for orientation comparisons. Reject
    # unresolved source normals rather than treating source defects as repairs.
    tri = p[f]
    e = tri[:, 1:]-tri[:, :1]
    scale = np.max(np.abs(e), axis=(1, 2))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("invalid feedback source triangle scale")
    normal = np.cross(e[:, 0]/scale[:, None], e[:, 1]/scale[:, None])
    if np.any(np.linalg.norm(normal, axis=1) <= 32*np.finfo(float).eps):
        raise ValueError("unresolved feedback source triangle normal")
    return p, f, d, h, current, nodes, edges, inverse, scale, normal


def _check_field(current, requested, edges, policy):
    if (not np.isfinite(current).all() or np.any(current <= 0)
            or np.any(current > requested)
            or np.any(current < requested*policy["min_fraction"]*(1-1e-12))):
        raise ValueError("core feedback exceeds permitted minimum thickness fraction or initial cap")
    a, b = current[edges[:, 0]], current[edges[:, 1]]
    worst = float(np.max(np.maximum(a, b)/np.minimum(a, b)))
    if not np.isfinite(worst) or worst > policy["max_neighbor_ratio"]*(1+1e-12):
        raise ValueError("core feedback thickness neighbor ratio exceeds limit")
    return worst


def _inner(p, nodes, d, h, *, move_caps=False, faces=None, tags=None):
    x = p.copy()
    x[nodes] += h[:, None]*d
    if not np.isfinite(x).all():
        raise ValueError("nonfinite feedback core coordinates")
    if move_caps:
        from .port_sizing import move_interiors

        x = move_interiors(p, x, faces, tags)
    return x


def _reversed(x, f, scale, normal):
    t = x[f]
    e = (t[:, 1:]-t[:, :1])/scale[:, None, None]
    with np.errstate(over="ignore", invalid="ignore"):
        n = np.cross(e[:, 0], e[:, 1])
        dot = np.einsum("ij,ij->i", n, normal)
    if not np.isfinite(dot).all():
        raise ValueError("unresolved feedback candidate orientation")
    bad = np.flatnonzero(dot <= 0)
    return None if not len(bad) else int(bad[0])


def _advance(h, requested, f, nodes, inverse, edges, kind, face_ids, policy):
    count = 1 if kind == "orientation" else 2 if kind == "contact" else 0
    if (not count or not isinstance(face_ids, list) or len(face_ids) != count
            or any(type(i) is not int or not 0 <= i < len(f) for i in face_ids)
            or face_ids != sorted(set(face_ids))):
        raise ValueError("invalid core feedback triangle witness")
    local = np.unique(inverse[f[face_ids]])
    local = local[local >= 0]
    if not len(local):
        raise ValueError("core feedback contact has no movable wall vertex")
    cap = h.copy()
    cap[local] *= policy["shrink_factor"]
    out = _propagate(cap, edges, policy["max_neighbor_ratio"])
    worst = _check_field(out, requested, edges, policy)
    if np.any(out > h) or not np.any(out < h):
        raise ValueError("core feedback failed to reduce the effective thickness")
    changed = np.flatnonzero(out < h)
    return out, dict(kind=kind, triangles=face_ids,
                     directly_reduced_nodes=nodes[local].tolist(),
                     reduced_node_count=int(len(changed)),
                     min_retained_fraction=float(np.min(out/requested)),
                     max_neighbor_ratio=worst)


def _report(policy, h, initial, requested, steps, edges):
    return dict(format=1, settings=policy, triangle_id_base=0, node_id_base=0,
                source_geometry_checked=True, core_surface_checked=True,
                retries=len(steps), attempts=len(steps)+1, operations=steps,
                reduced_nodes=int(np.count_nonzero(h < initial)),
                min_retained_fraction=float(np.min(h/requested)),
                min_effective_thickness=float(h.min()), max_effective_thickness=float(h.max()),
                max_effective_neighbor_ratio=_check_field(h, requested, edges, policy),
                source_coordinates_changed=False, swept_shell_checked=False,
                volume_mesh_checked=False, wedge_jacobian_checked=False)


def repair_core(points, faces, tags, inward, requested, config, *, initial=None, move_caps=False):
    """Repair only the inward core surface using structured contact feedback.

    All lengths use source coordinate units. Inward directions and requested
    (and optional already ray-capped initial) lengths follow sorted unique
    wall vertex IDs. Non-wall vertices stay fixed unless the new cap
    triangulation follows the projected rim displacements. The caller supplies
    appropriate cap-compatible directions; this does not qualify ports.

    Only a directly detected reversed triangle or TriangleContactError
    permits a retry. Invalid source geometry, missing CGAL, other backend
    errors, exhausted retries or a violated minimum fraction fail closed.
    """
    policy = settings(config)
    p, f, d, requested, h, nodes, edges, inverse, scale, normal = _validate(
        points, faces, tags, inward, requested, initial, policy)
    first = h.copy()
    check_intersections(p, f, context="feedback source")
    steps = []
    while True:
        inner = _inner(p, nodes, d, h, move_caps=move_caps, faces=f, tags=tags)
        reversed_face = _reversed(inner, f, scale, normal)
        if reversed_face is not None:
            kind, face_ids = "orientation", [reversed_face]
        else:
            try:
                check_intersections(inner, f, context="feedback core")
            except TriangleContactError as exc:
                kind, face_ids = "contact", list(exc.triangles)
            else:
                return CoreFeedback(inner, nodes.copy(), h.copy(),
                                    _report(policy, h, first, requested, steps, edges))
        if len(steps) >= policy["max_retries"]:
            raise ValueError("core feedback retry budget exhausted")
        h, step = _advance(h, requested, f, nodes, inverse, edges, kind, face_ids, policy)
        steps.append(step)


def verify_feedback(points, faces, tags, inward, requested, config, result, *, initial=None, move_caps=False):
    """Replay only recorded local reductions; recheck contact witnesses and final core.

    Does not repeat the global collision search at each rejected attempt.
    A recorded contact is checked on its exact pair of candidate triangles.
    Does not certify first-contact selection, swept layers or a volume mesh.
    """
    if not isinstance(result, CoreFeedback) or not isinstance(result.report, dict):
        raise ValueError("invalid core feedback result")
    policy = settings(config)
    p, f, d, requested, h, nodes, edges, inverse, scale, normal = _validate(
        points, faces, tags, inward, requested, initial, policy)
    first = h.copy()
    operations = result.report.get("operations")
    if not isinstance(operations, list) or len(operations) > policy["max_retries"]:
        raise ValueError("invalid core feedback operation budget")
    check_intersections(p, f, context="feedback source")
    steps = []
    for recorded in operations:
        if not isinstance(recorded, dict):
            raise ValueError("invalid core feedback operation")
        kind, face_ids = recorded.get("kind"), recorded.get("triangles")
        # Validate identities before indexing the candidate triangle array.
        out, step = _advance(h, requested, f, nodes, inverse, edges, kind, face_ids, policy)
        x = _inner(p, nodes, d, h, move_caps=move_caps, faces=f, tags=tags)
        reversed_face = _reversed(x, f, scale, normal)
        if kind == "orientation":
            if [reversed_face] != face_ids:
                raise ValueError("recorded orientation witness differs")
        else:
            if reversed_face is not None:
                raise ValueError("contact witness bypasses orientation gate")
            try:
                check_intersections(x, f[face_ids], context="feedback contact witness")
            except TriangleContactError as exc:
                if exc.triangles != (0, 1):
                    raise ValueError("recorded contact witness differs") from exc
            else:
                raise ValueError("recorded contact witness is not a collision")
        if step != recorded:
            raise ValueError("recorded core feedback reduction differs")
        h = out
        steps.append(step)
    inner = _inner(p, nodes, d, h, move_caps=move_caps, faces=f, tags=tags)
    if _reversed(inner, f, scale, normal) is not None:
        raise ValueError("replayed core reverses a triangle")
    check_intersections(inner, f, context="feedback core")
    if (not np.array_equal(result.inner, inner) or not np.array_equal(result.wall_nodes, nodes)
            or not np.array_equal(result.thickness, h)
            or result.report != _report(policy, h, first, requested, steps, edges)):
        raise ValueError("core feedback output differs from recorded replay")
    return dict(retries=len(steps), contact_witnesses_checked=True,
                final_core_surface_checked=True, candidate_search_repeated=False,
                swept_shell_checked=False, volume_mesh_checked=False)
