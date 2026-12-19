"""Layer spacing and explicitly sourced wall-thickness sample fields."""
import numpy as np

from .schema import keys, number, vector


def fractions(layers, growth=1.0):
    if type(layers) is not int or not 1 <= layers <= 1000:
        raise ValueError("layers must be an integer in [1,1000]")
    growth = number(growth, "layer growth")
    if not .1 <= growth <= 10:
        raise ValueError("layer growth must be in [0.1,10]")
    if growth == 1:
        return np.arange(layers + 1, dtype=float) / layers
    logw = np.arange(layers) * np.log(growth)
    w = np.exp(logw - logw.max())
    f = np.r_[0., np.cumsum(w) / w.sum()]
    f[-1] = 1.
    if np.any(np.diff(f) <= 0):
        raise ValueError("layer growth produces unresolved layer spacing")
    return f


def thickness_spec(value):
    if not isinstance(value, dict):
        return number(value, "wall.thickness")
    keys(value, ("source", "points", "values", "max_distance"), ("neighbors",))
    if value["source"] not in ("user_assumption", "image_derived_estimate"):
        raise ValueError("wall thickness requires explicit provenance")
    points, values = value["points"], value["values"]
    if (not isinstance(points, list) or not isinstance(values, list)
            or not len(points) or len(points) != len(values)):
        raise ValueError("wall thickness requires one positive value per sample point")
    xyz = np.array([vector(p, "thickness sample point") for p in points])
    v = np.array([number(x, "thickness sample") for x in values])
    if len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("duplicate wall thickness sample coordinates")
    distance = number(value["max_distance"], "wall thickness max_distance")
    neighbors = value.get("neighbors", 4)
    if type(neighbors) is not int or not 1 <= neighbors <= 32:
        raise ValueError("thickness neighbors must be in [1,32]")
    return xyz, v, distance, min(neighbors, len(xyz))


def thickness_values(spec, points):
    if not isinstance(spec, tuple):
        return np.full(len(points), spec)
    from scipy.spatial import cKDTree

    xyz, values, max_distance, k = spec
    d, idx = cKDTree(xyz).query(points, k=k)
    d, idx = np.asarray(d).reshape(len(points), k), np.asarray(idx).reshape(len(points), k)
    if not np.isfinite(d).all() or np.any(d[:, 0] > max_distance):
        raise ValueError("wall thickness sample coverage is incomplete")
    # Inverse-distance weighting, normalized by nearest distance to avoid
    # overflow, and exact interpolation at an existing sample.
    exact = d[:, 0] == 0
    ratio = np.divide(d[:, :1], d, out=np.zeros_like(d), where=d > 0)
    weights = np.where(d <= max_distance, ratio ** 2, 0.)
    result = np.empty(len(points))
    result[exact] = values[idx[exact, 0]]
    result[~exact] = np.sum(weights[~exact] * values[idx[~exact]], axis=1) / weights[~exact].sum(axis=1)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("invalid interpolated wall thickness")
    return result
