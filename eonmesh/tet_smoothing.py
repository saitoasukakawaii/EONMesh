"""Additional fixed-connectivity Tet4 objectives and guarded relocation targets."""

import numpy as np

from .schema import number
from .tet_angles import _PAIRS, dihedral_angles

METHODS = (
    "laplacian",
    "quality_weighted",
    "volume",
    "circumcenter",
    "gradient",
    "equipotential",
    "wcn",
)
OPTIONS = ("methods", "objective", "max_edge_fraction", "freeze_edge_ratio", "wcn", "blend_weights")


def controls(config):
    out = {}
    if "methods" in config:
        methods = config["methods"]
        if (
            not isinstance(methods, list)
            or not methods
            or any(m not in METHODS for m in methods)
            or len(methods) != len(set(methods))
        ):
            raise ValueError(f"repair.methods requires unique names from {METHODS}")
        out["methods"] = methods
    if "objective" in config:
        objective = config["objective"]
        if objective not in ("mean_ratio", "condition", "skewness", "wcn"):
            raise ValueError("invalid repair.objective")
        out["objective"] = objective
    if out.get("objective") == "wcn":
        out["wcn"] = wcn_settings(config.get("wcn", {}))
    elif "wcn" in config or "wcn" in out.get("methods", []):
        raise ValueError("WCN settings and directions require objective=wcn")
    if "blend_weights" in config:
        w = config["blend_weights"]
        if not isinstance(w, list) or not w or len(w) != len(out.get("methods", [])):
            raise ValueError("one blend weight required for each method")
        out["blend_weights"] = [number(v, "blend_weights") for v in w]
    for name in ("max_edge_fraction", "freeze_edge_ratio"):
        if name in config:
            out[name] = number(config[name], name)
    if out.get("max_edge_fraction", 1) > 1 or out.get("freeze_edge_ratio", 1) < 1:
        raise ValueError("invalid repair move or edge ratio limit")
    return out


def edge_limits(points, cells, cfg):
    """Displacement radii measured once on the reference mesh."""
    radii = np.full(len(points), np.inf)
    for start in range(0, len(cells), 32768):
        part = cells[start : start + 32768]
        x = points[part]
        length = np.linalg.norm(x[:, _PAIRS[:, 0]] - x[:, _PAIRS[:, 1]], axis=2)
        if "max_edge_fraction" in cfg:
            for j in range(4):
                shortest = length[:, (_PAIRS == j).any(axis=1)].min(axis=1)
                np.minimum.at(radii, part[:, j], shortest * cfg["max_edge_fraction"])
        if "freeze_edge_ratio" in cfg:
            freeze = length.max(axis=1) >= cfg["freeze_edge_ratio"] * length.min(axis=1)
            radii[part[freeze]] = 0
    return radii


def shape(points, cells, objective, wcn=None):
    """Return a score in [0,1], with 1 for a regular tetrahedron."""
    if objective == "skewness":
        theta = dihedral_angles(points, cells)
        regular = np.degrees(np.arccos(1 / 3))
        return np.minimum(theta.min(axis=1) / regular, (180 - theta.max(axis=1)) / (180 - regular))
    if objective not in ("condition", "wcn"):
        raise ValueError("unsupported shape score")
    # Centered vertices of a regular reference tet have isotropic covariance.
    # Thus the singular values below are proportional to those of the
    # regular-to-physical Jacobian, independent of local corner numbering.
    factor = _factor(wcn) if objective == "wcn" else None
    score = np.empty(len(cells))
    for i in range(0, len(cells), 32768):
        x = points[cells[i : i + 32768]]
        x = x - x[:, :1]
        if factor is not None:
            x = x @ factor
        s = np.linalg.svd(x - x.mean(axis=1, keepdims=True), compute_uv=False)
        score[i : i + len(x)] = 3 / (np.linalg.norm(s, axis=1) * np.linalg.norm(1 / s, axis=1))
    if not np.isfinite(score).all():
        raise ValueError("unresolved condition number")
    return score


def targets(methods, old, neighbors, opposite, volumes, ratios, gradient):
    """All incident cells are positive. Limit a singular solve to this candidate."""
    for method in methods:
        if method == "laplacian":
            yield neighbors.mean(axis=0)
        elif method == "quality_weighted":
            yield np.average(
                opposite.mean(axis=1), axis=0, weights=1 / np.maximum(ratios, 1e-6) ** 2
            )
        elif method == "gradient":
            yield gradient(old, opposite, ratios)
        elif method == "volume":
            yield old + 0.25 * np.average((opposite - old).sum(axis=1), axis=0, weights=volumes)
        elif method == "circumcenter":
            edges = opposite - old
            rhs = 0.5 * np.sum(edges**2, axis=2)
            try:
                centers = np.linalg.solve(edges, rhs[..., None])[..., 0]
            except np.linalg.LinAlgError:
                continue
            yield old + np.average(centers, axis=0, weights=volumes)


def evidence(before, after, cells, cfg):
    objective = cfg.get("objective", "mean_ratio")
    if objective == "mean_ratio":
        return {}
    a, b = (shape(p, cells, objective, cfg.get("wcn")) for p in (before, after))
    result = {
        "shape_score": {
            "objective": objective,
            "min_before": float(a.min()),
            "min_after": float(b.min()),
            "mean_before": float(a.mean()),
            "mean_after": float(b.mean()),
        }
    }

    if objective == "wcn":
        settings = cfg["wcn"]
        result["wcn"] = dict(
            power_mean_before=wcn_energy(a, settings),
            power_mean_after=wcn_energy(b, settings),
            selected_input_tets=int(wcn_mask(before, cells, settings).sum()),
        )
    return result


def candidates(methods, old, neighbors, opposite, volumes, ratios, gradient, settings, potential):
    """Evaluate trials separately or as a single normalized, positive blend."""
    weights = settings.get("blend_weights")
    blended = []
    for method in methods:
        if method == "wcn":
            target = wcn_target(old, opposite, settings["wcn"])
        elif method == "equipotential":
            target = potential()
        else:
            target = next(
                targets([method], old, neighbors, opposite, volumes, ratios, gradient), None
            )
        if target is not None and np.isfinite(target).all():
            if weights is None:
                yield target
            else:
                blended.append(target)
        elif weights is not None:
            return
    if weights is not None:
        yield old + np.average(
            np.asarray(blended) - old, axis=0, weights=np.asarray(weights) / max(weights)
        )


def wcn_settings(cfg):
    """One symmetric positive definite target metric in world coordinates."""
    from .schema import keys

    keys(cfg, (), ("metric", "power", "min_dihedral_deg", "max_dihedral_deg"))
    matrix = np.asarray(cfg.get("metric", np.eye(3).tolist()))
    if (
        matrix.shape != (3, 3)
        or matrix.dtype.kind not in "iuf"
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix, matrix.T)
        or not (matrix.diagonal() > 0).all()
    ):
        raise ValueError("WCN metric must be a symmetric positive definite 3x3 matrix")
    eigen = np.linalg.eigvalsh(matrix / matrix.diagonal().max())
    if eigen[0] < eigen[-1] * 1.0e-10:
        raise ValueError("indefinite or unresolved WCN metric")
    power = number(cfg.get("power", 4), "wcn.power")
    lo = number(cfg.get("min_dihedral_deg", 0), "wcn.min_dihedral_deg", positive=False)
    hi = number(cfg.get("max_dihedral_deg", 180), "wcn.max_dihedral_deg")
    if not 1 <= power <= 32 or not 0 <= lo < hi <= 180:
        raise ValueError("invalid WCN power or dihedral bounds")
    return dict(metric=matrix.tolist(), power=power, min_dihedral_deg=lo, max_dihedral_deg=hi)


def _factor(wcn):
    m = np.asarray(wcn["metric"], dtype=float)
    return np.linalg.cholesky(m / m.diagonal().max())


def wcn_mask(points, cells, wcn):
    lo, hi = wcn["min_dihedral_deg"], wcn["max_dihedral_deg"]
    if lo == 0 and hi == 180:
        return np.ones(len(cells), dtype=bool)
    angles = dihedral_angles(points, cells)
    return (angles.min(axis=1) < lo) | (angles.max(axis=1) > hi)


def wcn_energy(scores, wcn):
    """Power mean of the normalized metric condition numbers, scaled to avoid overflow."""
    smallest = scores.min()
    return float(np.mean((smallest / scores) ** wcn["power"]) ** (1.0 / wcn["power"]) / smallest)


def wcn_gradient(old, opposite, wcn):
    """Derivative of log(power mean condition) for a movable star center.

    For centered coordinates Y, kappa = ||Y||_F ||Y^+||_F / 3. The
    centered columns have zero sum, so the centering projection cancels
    from the derivative. SVD avoids forming a squared-condition matrix.
    """
    factor = _factor(wcn)
    x = (opposite - old) @ factor
    x = np.concatenate((np.zeros((len(x), 1, 3)), x), axis=1)
    x -= x.mean(axis=1, keepdims=True)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if np.any(s <= 0):
        raise ValueError("unresolved WCN gradient")
    sa = np.sum(s**2, axis=1)
    sb = np.sum(1 / s**2, axis=1)
    kappa = np.sqrt(sa * sb) / 3
    weights = (kappa / kappa.max()) ** wcn["power"]
    d = s / sa[:, None] - 1 / (s**3 * sb[:, None])
    return np.einsum("i,ij,ijk->k", weights / weights.sum(), u[:, 0, :] * d, vt) @ factor.T


def wcn_target(old, opposite, wcn):
    gradient = wcn_gradient(old, opposite, wcn)
    length = np.linalg.norm(gradient)
    shortest = np.linalg.norm(opposite - old, axis=2).min()
    if not np.isfinite(length) or length * shortest < 1.0e-14:
        return old
    return old - (0.25 * shortest / length) * gradient


def equipotential(points, cells, free, order, offsets, node, ids):
    """Solve the unit-conductance Dirichlet graph on the free local one-ring.

    The two-ring exterior and locked nodes are held fixed. Only the center
    of the solution is proposed. A closed patch without anchors is skipped.
    """
    unknown = ids[free[ids]]
    if len(unknown) > 128:
        return None
    index = {i: j for j, i in enumerate(unknown)}
    matrix = np.zeros((len(unknown), len(unknown)))
    rhs = np.zeros((len(unknown), 3))
    anchored = False
    for i, u in enumerate(unknown):
        star = order[offsets[u] : offsets[u + 1]] // 4
        adj = np.unique(cells[star])
        matrix[i, i] = len(adj) - 1
        for v in adj:
            if u == v:
                continue
            if v in index:
                matrix[i, index[v]] = -1.0
            else:
                anchored = True
                rhs[i] += points[v] - points[node]
    if not anchored:
        return None
    return points[node] + np.linalg.solve(matrix, rhs)[index[node]]
