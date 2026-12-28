"""Weighted condition-number smoothing for bounded, shared Tet10 midsides."""

import numpy as np

from .tet10_quality import EDGE_ORDER, _grad
from .tet10_subdivision import audit_recursive
from .tet_smoothing import _factor

# Rows of E are edges of a regular tetrahedron. Evaluate all interpolation
# nodes, the four face centers and centroid. Positivity uses separate bounds.
_E = np.array([[1.0, 0, 0], [0.5, np.sqrt(0.75), 0], [0.5, np.sqrt(3.0) / 6, np.sqrt(2.0 / 3)]])
_L = np.vstack(
    (np.eye(4), np.eye(4)[list(EDGE_ORDER)].mean(axis=1), (1.0 - np.eye(4)) / 3, np.full(4, 0.25))
)
_D = np.linalg.inv(_E) @ _grad(_L).transpose(0, 2, 1)


def _jacobian(x, F):
    return (_D[None] @ (x[:, None] - x[:, None, :1])) @ F


def objective(p, c, wcn, *, gradient=False):
    """Log of a power mean over cells and samples, plus its coordinate derivative."""
    F = _factor(wcn)
    power = wcn["power"]
    k = np.empty((len(c), len(_L)))
    for start in range(0, len(c), 1024):
        sec = slice(start, start + 1024)
        j = _jacobian(p[c[sec]], F)
        values = np.linalg.svd(j, compute_uv=False)
        if np.any(values <= 0) or np.any(np.linalg.det(j) <= 0):
            raise ValueError("nonpositive or unresolved sampled Tet10 Jacobian")
        k[sec] = np.linalg.norm(values, axis=2) * np.linalg.norm(1 / values, axis=2) / 3
    high = k.max()
    w = (k / high) ** power
    loss = float(np.log(high) + np.log(w.mean()) / power)
    if not gradient:
        return loss, k.max(axis=1)
    w /= w.sum()
    g = np.zeros_like(p, dtype=float)
    for start in range(0, len(c), 512):
        sec = slice(start, start + 512)
        u, s, vt = np.linalg.svd(_jacobian(p[c[sec]], F))
        d = s / (s**2).sum(axis=2, keepdims=True) - 1 / (
            s**3 * (1 / s**2).sum(axis=2, keepdims=True)
        )
        dj = ((u * d[:, :, None, :]) @ vt) @ F.T
        dg = np.einsum("skn,eski,es->eni", _D, dj, w[sec], optimize=True)
        np.add.at(g, c[sec], dg)
    return loss, k.max(axis=1), g


def smooth(points, cells, free, limits, wcn, iterations):
    """Backtrack simultaneous descent, guarding the maximum and all curved maps."""
    p = points.copy()
    loss, k = objective(p, cells, wcn)
    report = dict(before=float(np.exp(loss)), max_before=float(k.max()), steps=[])
    if len(free) and iterations:
        for _ in range(iterations):
            loss, k, g = objective(p, cells, wcn, gradient=True)
            # Diagonal scaling allows small and large cells in one solve.
            step = g[free] * limits[:, None] ** 2
            norm = (np.linalg.norm(step, axis=1) / limits).max()
            if norm < 1e-15:
                break
            step /= norm
            frozen = np.zeros(len(step), bool)
            for halve in range(14):
                z = p[free] - points[free] - step * (0.5**halve)
                z /= np.maximum(1.0, np.linalg.norm(z, axis=1) / limits)[:, None]
                x = p.copy()
                x[free] = points[free] + z
                x[free[frozen]] = p[free[frozen]]
                if not audit_recursive(x, cells)["all_positive"]:
                    continue
                val, trial = objective(x, cells, wcn)
                if halve >= 2 and trial.max() > k.max() * (1 + 1e-12):
                    affected = np.unique(cells[trial > k.max() * (1 + 1e-12), 4:])
                    frozen |= np.isin(free, affected)
                    continue
                if val < loss - 1e-13 and trial.max() <= k.max() * (1 + 1e-12):
                    report["steps"].append(
                        dict(
                            backtracks=halve,
                            frozen=int(frozen.sum()),
                            objective=float(np.exp(val)),
                            maximum=float(trial.max()),
                        )
                    )
                    p = x
                    break
            else:
                break
    loss, k = objective(p, cells, wcn)
    move = np.linalg.norm(p - points, axis=1)
    report.update(
        after=float(np.exp(loss)),
        max_after=float(k.max()),
        moved=int((move > 0).sum()),
        max_motion_m=float(move.max()),
    )
    return p, k, report
