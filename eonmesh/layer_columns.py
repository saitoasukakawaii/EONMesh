"""Geometry-only audit of straight, oriented Wedge6 layer columns."""
import numpy as np

from .schema import number
from .layers import fractions


def reconstruct_columns(wedges, npoints, layers):
    """Return original point IDs in wall-to-core order, one row per column.

    Wedge lower/upper faces are ordered from core toward wall. Every
    vertical edge must belong to a single unbranched chain of the requested
    length; duplicate appearances in adjoining wedges are expected.
    """
    w = np.asarray(wedges)
    if (type(npoints) is not int or npoints <= 0 or type(layers) is not int
            or not 1 <= layers <= 1000 or w.ndim != 2 or w.shape[1] != 6
            or not len(w) or w.dtype.kind not in "iu" or w.min() < 0
            or w.max() >= npoints or np.any(np.diff(np.sort(w, axis=1), axis=1) == 0)):
        raise ValueError("invalid Wedge6 layer connectivity")
    edges = np.unique(np.column_stack((w[:, :3].ravel(), w[:, 3:].ravel())), axis=0)
    a, b = edges.astype(np.intp).T
    if len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b):
        raise ValueError("branched or merged wedge column")
    start = np.setdiff1d(a, b)
    if not len(start) or len(edges) != len(start)*layers:
        raise ValueError("invalid wedge column length or cycle")
    forward = np.full(npoints, -1, dtype=np.intp)
    forward[a] = b
    chains = np.empty((len(start), layers+1), dtype=np.intp)
    chains[:, 0] = start
    for k in range(layers):
        nxt = forward[chains[:, k]]
        if np.any(nxt < 0):
            raise ValueError("incomplete wedge column")
        chains[:, k+1] = nxt
    if np.any(forward[chains[:, -1]] >= 0) or len(np.unique(chains)) != chains.size:
        raise ValueError("cyclic or overlapping wedge column")
    if len(np.unique(np.r_[a, b])) != chains.size:
        raise ValueError("unvisited wedge column nodes")
    return chains[:, ::-1].copy()


def audit_columns(points, wedges, *, layers, growth=1., thickness=None, rtol=1e-7):
    """Reconstruct relative layer spacing and straightness; reject violations.

    Thickness is optional: a positive scalar or one target per row of
    reconstruct_columns, in the coordinate units of points. This checks
    column geometry only, not Wedge6 Jacobians or global shell collision.
    """
    p = np.asarray(points)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all()):
        raise ValueError("invalid layer coordinates")
    tol = number(rtol, "column tolerance")
    if tol > .01:
        raise ValueError("column tolerance too large")
    f = fractions(layers, growth)
    col = reconstruct_columns(wedges, len(p), layers)
    p = p.astype(float, copy=False)
    min_length, max_length, max_error, max_thickness_error = np.inf, 0., 0., 0.
    target = None
    if thickness is not None:
        raw = np.asarray(thickness)
        if raw.ndim == 0:
            target = number(thickness, "layer thickness")
        elif (raw.shape == (len(col),) and raw.dtype.kind in "iuf"
                and np.isfinite(raw).all() and np.all(raw > 0)):
            target = raw.astype(float, copy=False)
        else:
            raise ValueError("invalid per-column layer thickness targets")
    for begin in range(0, len(col), 16384):
        x = p[col[begin:begin+16384]]
        x = x-x[:, :1]
        scale = np.max(np.abs(x), axis=(1, 2))
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("invalid layer column scale")
        x /= scale[:, None, None]
        end = x[:, -1]
        length = np.linalg.norm(end, axis=1)
        if np.any(length <= 0) or not np.isfinite(length).all():
            raise ValueError("collapsed layer column")
        # Compare each vector increment with its expected fraction of the
        # full wall-to-core vector, including the direction (no foldback).
        steps = np.diff(x, axis=1)
        expected = np.diff(f)[None, :, None]*end[:, None, :]
        rel = np.linalg.norm(steps-expected, axis=2)/(length[:, None]*np.diff(f))
        error = float(rel.max())
        if not np.isfinite(error) or error > tol:
            raise ValueError("layer column growth or straightness differs")
        total = scale*length
        if np.any(total <= 0) or not np.isfinite(total).all():
            raise ValueError("nonfinite layer thickness")
        if target is not None:
            expected_total = target[begin:begin+len(x)] if isinstance(target, np.ndarray) else target
            err = float(np.max(np.abs(total/expected_total-1.)))
            if not np.isfinite(err) or err > tol:
                raise ValueError("layer column thickness differs")
            max_thickness_error = max(max_thickness_error, err)
        min_length = min(min_length, float(total.min()))
        max_length = max(max_length, float(total.max()))
        max_error = max(max_error, error)
    return dict(columns=len(col), layers=layers, growth=float(growth),
                min_thickness=min_length, max_thickness=max_length,
                max_relative_step_error=max_error,
                max_relative_thickness_error=None if target is None else max_thickness_error,
                relative_tolerance=tol, jacobian_checked=False,
                collision_checked=False)
