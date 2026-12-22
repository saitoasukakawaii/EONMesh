"""Prescribed local fluid-layer thickness on the source wall graph."""
import numpy as np

from .layers import thickness_spec, thickness_values
from .schema import number


def settings(config):
    """Return a scalar/sample specification and an optional edge-ratio cap."""
    raw = config["thickness"]
    spec = thickness_spec(raw) if isinstance(raw, dict) else number(raw, "boundary_layer.thickness")
    guarded = "clearance_guard" in config
    if guarded:
        from .layer_clearance import settings as clearance_settings

        clearance_settings(config["clearance_guard"])
    bounded = isinstance(raw, dict) or guarded or "feedback_guard" in config or "branch_repair" in config
    limit = config.get("max_neighbor_ratio", 1.5 if bounded else None)
    if limit is not None:
        limit = number(limit, "boundary_layer.max_neighbor_ratio")
        if not 1 <= limit <= 10:
            raise ValueError("boundary_layer.max_neighbor_ratio must be in [1,10]")
    elif "max_neighbor_ratio" in config:
        raise ValueError("boundary_layer.max_neighbor_ratio must be numeric")
    if "branch_repair" in config:
        from .layer_branch import controls

        controls(config, limit)
    elif "feedback_guard" in config:
        from .layer_feedback_bundle import controls

        controls(config, limit)
    return spec, limit


def enabled(config):
    """Only opt-in recipes extend the retained report contract."""
    return (isinstance(config.get("thickness"), dict) or "max_neighbor_ratio" in config
            or "clearance_guard" in config or "feedback_guard" in config or "branch_repair" in config)


def wall_targets(points_si, wall, config, scale):
    """Evaluate thickness in recipe units on the original/final wall nodes.

    Generation converts its wall coordinates to SI first, exactly as in the
    exported mesh. Readback uses the same SI coordinates and recipe scale.
    Thickness is prescribed, not inferred from flow, curvature or tissue.
    Excessive neighbor ratios are rejected rather than silently clipped.
    """
    scale = number(scale, "boundary layer coordinate scale")
    p, f = np.asarray(points_si), np.asarray(wall)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or f.ndim != 2 or f.shape[1] != 3
            or f.dtype.kind not in "iu" or not len(f)
            or f.min() < 0 or f.max() >= len(p)
            or np.any(np.diff(np.sort(f, axis=1), axis=1) == 0)):
        raise ValueError("invalid layer wall geometry")
    spec, limit = settings(config)
    nodes = np.unique(f)
    query = p[nodes].astype(float)/scale
    if not np.isfinite(query).all():
        raise ValueError("invalid layer wall coordinates in recipe units")
    h = thickness_values(spec, query)
    if not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError("invalid prescribed boundary layer thickness")
    local = np.searchsorted(nodes, f)
    edges = np.unique(np.sort(local[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    a, b = h[edges[:, 0]], h[edges[:, 1]]
    with np.errstate(over="ignore"):
        worst = float(np.max(np.maximum(a, b)/np.minimum(a, b)))
    if not np.isfinite(worst) or (limit is not None and worst > limit*(1+1e-12)):
        raise ValueError("boundary layer thickness neighbor ratio exceeds limit")
    report = dict(mode="sampled" if isinstance(spec, tuple) else "constant",
                  wall_nodes=int(len(nodes)), wall_edges=int(len(edges)),
                  min_target_recipe_units=float(h.min()),
                  max_target_recipe_units=float(h.max()),
                  max_neighbor_ratio=worst, neighbor_ratio_limit=limit)
    return nodes, h, report


def audit(points_si, wall, wedges, config, scale):
    """Bind every reconstructed column to its prescribed wall-side target."""
    from .layer_columns import audit_columns, reconstruct_columns

    if "feedback_guard" in config or "branch_repair" in config:
        raise ValueError("feedback_guard or branch_repair requires source-bound feedback evidence")
    nodes, h, report = wall_targets(points_si, wall, config, scale)
    columns = reconstruct_columns(wedges, len(points_si), config["layers"])
    wall_ids = columns[:, 0]
    if not np.array_equal(np.sort(wall_ids), nodes):
        raise ValueError("boundary layer column wall identities differ from wall triangles")
    reduction = None
    if "clearance_guard" in config:
        from .layer_clearance import limit

        # Recover the wall-to-core direction in original wall-node order.
        # This audits the retained direction field, not the original normal
        # smoothing or the mesher's collision-search history.
        order = np.argsort(wall_ids)
        xyz = np.asarray(points_si, dtype=float)
        vectors = xyz[columns[order, -1]]-xyz[columns[order, 0]]
        lengths = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("invalid clearance_guard reconstructed column direction")
        h, reduction = limit(xyz/scale, wall, nodes, vectors/lengths[:, None], h,
                             config["clearance_guard"],
                             max_neighbor_ratio=report["neighbor_ratio_limit"])
    targets = h[np.searchsorted(nodes, wall_ids)]*scale
    result = audit_columns(points_si, wedges, layers=config["layers"],
                           growth=config.get("growth", 1), thickness=targets)
    reduced = reduction is not None and reduction["reduced_nodes"] > 0
    report.update(column_thickness=result, coordinate_scale_to_m=float(scale),
                  wall_identities_verified=True, prescribed_thickness_verified=not reduced,
                  automatic_thickness_reduction=reduced)
    if reduction is not None:
        report.update(clearance_guard=reduction, effective_thickness_verified=True)
    return report
