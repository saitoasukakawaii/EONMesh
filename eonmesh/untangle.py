"""Interior-only validity recovery on an oriented Tet4 complex."""

import numpy as np

from .quality import _OUTWARD, _boundary, _validate, analyze
from .schema import keys


def _invalid(p, t):
    v = p[t]
    edges = v[:, 1:] - v[:, :1]
    det = np.linalg.det(edges)
    scale = np.max(np.ptp(v, axis=1), axis=1)
    if not np.isfinite(det).all():
        raise ValueError("invalid determinant in untangle")
    return det <= 256 * np.finfo(float).eps * scale**3


def untangle(points, cells, regions, config):
    """Maximize the minimum signed distance to opposite faces, one star at a time.

    A single vertex has an affine determinant in each incident tet. The
    Chebyshev center of its kernel restores all of them if the kernel has
    interior. Coupled tangles without a feasible single move may fail.
    """
    from scipy.optimize import linprog

    keys(config, (), ("passes",))
    passes = config.get("passes", 5)
    if type(passes) is not int or not 1 <= passes <= 50:
        raise ValueError("untangle.passes must be in [1,50]")
    p, t, r = map(np.asarray, (points, cells, regions))
    _validate(p, t, r)
    x = p.astype(float, copy=True)
    faces = _boundary(t, r)[0]
    fixed = np.zeros(len(p), dtype=bool)
    fixed[faces] = True
    # Also freeze regions that touch only along an edge or at a vertex.
    labels = np.zeros(len(p), dtype=r.dtype)
    labels[t] = r[:, None]
    fixed[t[labels[t] != r[:, None]]] = True
    order = np.argsort(t.ravel(), kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(t.ravel().astype(np.intp)))]
    bad = _invalid(x, t)
    initial = int(bad.sum())
    for _ in range(passes):
        if not bad.any():
            break
        changed = False
        for node in np.unique(t[bad]):
            if fixed[node]:
                continue
            entries = order[offsets[node] : offsets[node + 1]]
            star, local = divmod(entries, 4)
            if not bad[star].any():
                continue
            opposite = t[star[:, None], _OUTWARD[local]]
            origin = x[opposite].mean(axis=(0, 1))
            scale = np.max(np.abs(x[opposite] - origin))
            if scale == 0:
                continue
            a, b, c = ((x[opposite] - origin) / scale).transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            area = np.linalg.norm(normal, axis=1)
            if np.any(area <= 0):
                continue
            normal /= area[:, None]
            fit = linprog(
                [0, 0, 0, -1],
                A_ub=np.column_stack((normal, np.ones(len(star)))),
                b_ub=np.einsum("ij,ij->i", a, normal),
                bounds=[(None, None)] * 3 + [(0, None)],
                method="highs",
            )
            if not fit.success or fit.x[3] <= 0:
                continue
            old = x[node].copy()
            x[node] = origin + scale * fit.x[:3]
            if _invalid(x, t[star]).any():
                x[node] = old
                continue
            changed = True
            bad[star] = False
        if not changed:
            break
    if bad.any():
        raise ValueError(f"untangle failed with {bad.sum()} unresolved cells and fixed boundaries")
    result = analyze(x, t, r)
    return x, dict(
        initial_invalid=initial,
        moved_nodes=int(np.any(x != p, axis=1).sum()),
        locked_nodes=int(fixed.sum()),
        min_mean_ratio=float(result.mean_ratio.min()),
    )
