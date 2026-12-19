"""Bounded, deterministic log-Euclidean anisotropic metric gradation."""
import numpy as np

from .schema import number
from .metric import _spd


class MetricGradationError(ValueError):
    """No qualified metric candidate within the requested bounds."""


def _spectral(matrix, fn):
    values, vectors = np.linalg.eigh(matrix)
    out = (vectors*fn(values)[:, None, :])@vectors.transpose(0, 2, 1)
    return (out+out.transpose(0, 2, 1))*.5


def _inputs(metrics, edges):
    m = np.asarray(metrics)
    e = np.asarray(edges)
    if (m.ndim != 3 or m.shape[1:] != (3, 3) or not len(m)
            or m.dtype.kind not in "iuf" or e.ndim != 2 or e.shape[1] != 2
            or e.dtype.kind not in "iu" or not len(e)
            or e.min() < 0 or e.max() >= len(m) or np.any(e[:, 0] == e[:, 1])):
        raise ValueError("invalid metric graph")
    m = m.astype(float, copy=False)
    _spd(m)
    e = np.unique(np.sort(e, axis=1), axis=0).astype(np.intp)
    return m, e


def edge_log_jumps(metrics, edges):
    """Unique undirected edge jumps ||log(M_i)-log(M_j)||_F, in sorted order."""
    m, e = _inputs(metrics, edges)
    logm = _spectral(m, np.log)
    return e, np.linalg.norm((logm[e[:, 0]]-logm[e[:, 1]]).reshape(-1, 9), axis=1)


def smooth(metrics, edges, *, factor=1.3, fixed_nodes=(),
           max_log_change=2., max_passes=200, backend="python"):
    """Return SPD candidate and receipt, or fail without modifying input.

    Enforce a log-Euclidean graph jump <= 2 log(factor), using simultaneous
    averaged projections onto edge constraints with exact fixed-node values.
    For isotropic tensors this Frobenius bound is stricter than the usual
    scalar size factor. It is not a certificate of a general Loewner-order
    bound for noncommuting tensors, and may coarsen as well as refine.
    The caller selects a fixed graph, any anchors and a total per-node
    Frobenius log-change cap. No geometry or solution fields are changed.
    """
    m, e = _inputs(metrics, edges)
    if backend not in ("python", "native"):
        raise ValueError("unknown metric backend")
    if backend == "python" and (len(e) > 200000 or len(m) > 200000):
        raise ValueError("reference metric gradation graph size exceeded")
    factor = number(factor, "gradation factor")
    cap = number(max_log_change, "maximum metric log change")
    if not 1 < factor <= 10 or type(max_passes) is not int or not 1 <= max_passes <= 1000:
        raise ValueError("invalid metric gradation controls")
    fixed = np.asarray(fixed_nodes)
    if (fixed.ndim != 1 or (len(fixed) and (fixed.dtype.kind not in "iu"
            or fixed.min() < 0 or fixed.max() >= len(m) or len(np.unique(fixed)) != len(fixed)))):
        raise ValueError("invalid fixed metric nodes")
    locked = np.zeros(len(m), dtype=bool)
    locked[fixed.astype(np.intp)] = True
    left, right = e.T
    movable = (~locked[left]).astype(float)+(~locked[right]).astype(float)
    deg = np.bincount(e.ravel(), minlength=len(m))
    deg = np.maximum(deg, 1)
    limit = 2*np.log(factor)
    tol = 1e-10*max(1., limit)
    logm = _spectral(m, np.log)
    x = logm.copy()

    def jumps(a):
        delta = a[left]-a[right]
        return delta, np.linalg.norm(delta.reshape(-1, 9), axis=1)

    _, initial = jumps(x)
    if np.any((movable == 0)&(initial > limit+tol)):
        raise MetricGradationError("incompatible fixed metric edge")
    if backend == "native":
        from ._native import core
        try:
            raw, records = core().gradation(logm.reshape(-1, 9), e, np.flatnonzero(locked),
                                            limit, max_passes)
        except ValueError as exc:
            raise MetricGradationError(str(exc)) from exc
        x = raw.reshape(m.shape)
        k = len(records)-1
    else:
        records = []
        for k in range(max_passes+1):
            delta, length = jumps(x)
            peak = float(length.max())
            records.append(peak)
            if peak <= limit+tol:
                break
            if k == max_passes:
                raise MetricGradationError("metric gradation did not converge")
            fraction = np.zeros(len(e))
            active = (length > limit)&(movable > 0)
            fraction[active] = (1-limit/length[active])/movable[active]
            change = fraction[:, None, None]*delta
            correction = np.zeros_like(x)
            np.add.at(correction, left, -change)
            np.add.at(correction, right, change)
            correction[locked] = 0.
            x += correction/deg[:, None, None]
            if not np.isfinite(x).all():
                raise MetricGradationError("nonfinite log metric candidate")

    displacement = np.linalg.norm((x-logm).reshape(-1, 9), axis=1)
    if displacement.max() > cap+tol:
        raise MetricGradationError("metric gradation exceeds log-change budget")
    # Unchanged vertices, including anchors and isolated nodes, remain exact.
    changed = np.any(x != logm, axis=(1, 2))
    out = m.copy()
    if changed.any():
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            out[changed] = _spectral(x[changed], np.exp)
    try:
        _spd(out)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise MetricGradationError("metric gradation violates SPD contract") from exc
    _, final = edge_log_jumps(out, e)
    actual = np.linalg.norm((_spectral(out, np.log)-logm).reshape(-1, 9), axis=1)
    # Round-trip exp/log and the input metric condition cap can amplify error;
    # audit the actual returned tensors instead of trusting the iterate.
    if (final.max() > limit+tol or actual.max() > cap+tol
            or not np.array_equal(out[locked], m[locked])):
        raise MetricGradationError("returned metric failed independent graph audit")
    return out, dict(format=1, metric="log-Euclidean Frobenius",
                     factor=factor, jump_limit=float(limit), absolute_tolerance=tol,
                     initial_max_jump=float(initial.max()), final_max_jump=float(final.max()),
                     max_log_change=float(actual.max()), log_change_limit=cap,
                     edges=len(e), fixed_nodes=int(locked.sum()),
                     changed_nodes=int(changed.sum()), iterations=k,
                     iteration_max_jumps=records, fixed_preserved=True,
                     directional_loewner_bound_verified=False,
                     remesh_performed=False)
