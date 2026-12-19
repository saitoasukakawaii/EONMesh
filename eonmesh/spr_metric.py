"""Frozen nodal size tensors and guarded metric mean-ratio ascent for Tet4."""

import numpy as np

from .quality import _OUTWARD
from .tet_angles import angle_margin


def tensors(points, analysis, settings, scale):
    """Extend area-weighted FSI normals from the nearest interface node."""
    ratio = settings["ratio"]
    eye = np.eye(3)
    if ratio == 1:
        return np.broadcast_to(eye, (len(points), 3, 3))
    wall = analysis.faces[analysis.neighbors >= 0]
    if not len(wall):
        raise ValueError("anisotropic SPR needs a fluid-solid interface")
    from scipy.spatial import cKDTree

    normal = np.zeros_like(points, dtype=float)
    a, b, c = points[wall.T]
    area = np.cross(b - a, c - a)
    for col in wall.T:
        np.add.at(normal, col, area)
    ids = np.unique(wall)
    dist, near = cKDTree(points[ids]).query(points)
    n = normal[ids[near]]
    length = np.linalg.norm(n, axis=1, keepdims=True)
    # A cancelling normal has no preferred direction and gives identity.
    n /= np.where(length > 0, length, 1)
    stretch = 1 + (ratio - 1) * np.exp(-dist / (settings["decay"] * scale))
    return eye + (stretch[:, None, None] ** 2 - 1) * n[:, :, None] * n[:, None, :]


def scores(x, metric):
    """Signed six-volume, Euclidean and metric MR. x ends in (4,3)."""
    u, v, w = (x[..., i, :] - x[..., 0, :] for i in (1, 2, 3))
    d = np.einsum("...i,...i->...", u, np.cross(v, w))
    # Sum of six edge dyadics = four times centered second moment.
    y = x - x.mean(axis=-2, keepdims=True)
    scatter = 4 * (y.swapaxes(-1, -2) @ y)
    trace = np.trace(scatter, axis1=-2, axis2=-1)
    weighted = np.einsum("...ij,...ij->...", metric, scatter)
    numerator = 12 * np.cbrt(d / 2) ** 2
    return d, numerator / trace, numerator * np.cbrt(np.linalg.det(metric)) / weighted


def quality(points, cells, field):
    result = np.empty(len(cells))
    for start in range(0, len(cells), 32768):
        block = cells[start : start + 32768]
        result[start : start + len(block)] = scores(points[block], field[block].mean(axis=1))[2]
    return result


def acceptable(new, old):
    """Keep both the floor and mean, without adding poor elements."""
    valid = (new.min(axis=-1) >= old.min() - 1e-12) & (new.sum(axis=-1) >= old.sum() - 1e-12)
    for cutoff in (0.2, 0.3, 0.4):
        valid &= (new < cutoff).sum(axis=-1) <= (old < cutoff).sum()
    return valid


def _step(points, node, ring, field):
    # Rotate the moving vertex to column 0 with an even permutation.
    slot = np.argmax(ring == node, axis=1)
    opp = np.take_along_axis(ring, _OUTWARD[slot], axis=1)
    ids = np.column_stack((np.full(len(ring), node), opp))
    x = points[ids]
    m = field[ids].mean(axis=1)
    a, b, c = np.moveaxis(x[:, 1:], 1, 0)
    n = np.cross(b - a, c - a)
    h = np.einsum("ij,ij->i", n, points[node] - a)
    # Exact gradient of log(metric MR) with frozen nodal tensors.
    d, q, mq = scores(x, m)
    y = x - x.mean(axis=1, keepdims=True)
    den = 4 * np.einsum("nki,nij,nkj->n", y, m, y)
    grad = (2.0 / 3) * n / h[:, None] - 8 * np.einsum("nij,nj->ni", m, y[:, 0]) / den[:, None]
    weights = (mq.min() / mq) ** 6
    raw = np.stack((weights @ grad, grad[mq.argmin()], grad.mean(axis=0)))
    dirs = np.linalg.solve(m.mean(axis=0), raw.T).T
    norms = np.linalg.norm(dirs, axis=1)
    dirs /= np.where(norms > 0, norms, 1)[:, None]
    span = np.linalg.norm(x[:, 1:] - points[node], axis=2).min()
    steps = span * 0.25 * np.exp2(-np.arange(8))
    trial = points[node] + (dirs[:, None, :] * steps[None, :, None]).reshape(-1, 3)
    batch = np.broadcast_to(x, (len(trial), *x.shape)).copy()
    batch[:, :, 0] = trial[:, None, :]
    det, euclid, metric = scores(batch, m)
    minimum = metric.min(axis=1)
    valid = (det > 0.1 * d).all(axis=1) & (minimum > mq.min() + 1e-9)
    valid &= acceptable(euclid, q) & acceptable(metric, mq)
    choices = np.flatnonzero(valid)
    if not len(choices):
        return None
    # Check angles only for promising line-search candidates.
    local = np.vstack((points[node], trial[choices], points[opp].reshape(-1, 3)))
    t = np.tile(np.arange(3 * len(ring)).reshape(-1, 3) + len(choices) + 1, (len(choices) + 1, 1))
    t = np.column_stack((np.repeat(np.arange(len(choices) + 1), len(ring)), t))
    angles = angle_margin(local, t).reshape(len(choices) + 1, -1)
    ok = angles[1:].min(axis=1) >= angles[0].min() - 1e-10
    ok &= (angles[1:] < 10).sum(axis=1) <= (angles[0] < 10).sum()
    if ok.any():
        selection = choices[ok]
        return trial[selection[minimum[selection].argmax()]]
    return None


def smooth(points, cells, field, fixed, target):
    """Gauss-Seidel sweep. Recompute every star from the last accepted positions."""
    values = quality(points, cells, field)
    worst = np.full(len(points), np.inf)
    np.minimum.at(worst, cells.ravel(), np.repeat(values, 4))
    ids = np.flatnonzero(~fixed & (worst < target))
    order = np.argsort(cells.ravel(), kind="stable") // 4
    offsets = np.r_[0, np.cumsum(np.bincount(cells.ravel(), minlength=len(points)))]
    count = 0
    for i in ids[np.argsort(worst[ids], kind="stable")]:
        ring = cells[order[offsets[i] : offsets[i + 1]]]
        candidate = _step(points, i, ring, field)
        if candidate is not None:
            points[i] = candidate
            count += 1
    return count
