"""Closest points on a registered triangular reference wall in metres."""
from pathlib import Path

import numpy as np

from .config import SCALES
from .lumen_path import _boxes


class TriangleProjector:
    """Project onto triangle interiors, edges or vertices using a box hierarchy."""

    @classmethod
    def from_stl(cls, path, *, units, backend="python"):
        from .surface_prep import _read

        if Path(path).suffix.lower() != ".stl" or type(units) is not str or units not in SCALES:
            raise ValueError("expected an STL path and explicit m, cm, mm or um units")
        points, faces, _ = _read(path, None)
        return cls(points*SCALES[units], faces, backend=backend)

    def __init__(self, points, faces, *, backend="python"):
        p, f = map(np.asarray, (points, faces))
        if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
                or not np.isfinite(p).all() or f.ndim != 2 or f.shape[1] != 3
                or not 1 <= len(f) <= 1000000 or f.dtype.kind not in "iu"
                or f.min() < 0 or f.max() >= len(p)):
            raise ValueError("invalid triangle reference")
        self._native = None
        if backend == "native":
            from .native import core
            self._native = core().Surface(p, f)
            return
        if backend != "python":
            raise ValueError("unknown projection backend")
        self.xyz = p.astype(float, copy=False)[f]
        edges = np.roll(self.xyz, -1, axis=1)-self.xyz
        normal = np.cross(edges[:,0], edges[:,1])
        area = np.linalg.norm(normal, axis=1)
        span2 = np.sum(edges*edges, axis=2).max(axis=1)
        if not np.isfinite(area).all() or np.any(area <= 64*np.finfo(float).eps*span2):
            raise ValueError("degenerate reference triangle")
        self.normal = normal / area[:,None]
        self.tree = _boxes(self.xyz.min(axis=1), self.xyz.max(axis=1), np.arange(len(f)))

    def _nearest(self, x, ids):
        xyz, normal = self.xyz[ids], self.normal[ids]
        edges = np.roll(xyz, -1, axis=1)-xyz
        delta = x-xyz
        # The perpendicular foot is valid inside all three directed sides.
        side = np.sum(np.cross(edges, delta)*normal[:,None,:], axis=2)
        foot = x - np.sum(delta[:,0]*normal, axis=1)[:,None]*normal
        t = np.sum(delta*edges, axis=2)/np.sum(edges*edges, axis=2)
        on_edge = xyz + np.clip(t, 0., 1.)[:,:,None]*edges
        candidates = np.concatenate((foot[:,None,:], on_edge), axis=1)
        dist2 = np.sum((candidates-x)**2, axis=2)
        dist2[np.any(side < 0, axis=1),0] = np.inf
        # Stable tie break by original face ID, even across different leaves.
        i, j = divmod(int(np.argmin(dist2)), 4)
        return (float(dist2[i,j]), int(ids[i])), candidates[i,j].copy()

    def __call__(self, point):
        x = np.asarray(point)
        if x.shape != (3,) or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("expected a finite 3D projection query")
        x = x.astype(float, copy=False)
        if self._native is not None:
            return self._native.project(x[None, :])[0]
        best, result = (np.inf, len(self.xyz)), None
        stack = [(0., self.tree)]
        while stack:
            bound, (_, _, ids, children) = stack.pop()
            if bound > best[0]:
                continue
            if children:
                pending = []
                for child in children:
                    lo, hi = child[:2]
                    d = np.maximum(np.maximum(lo-x, x-hi), 0.)
                    pending.append((float(np.sum(d*d)), child))
                stack.extend(sorted(pending, key=lambda pair: pair[0], reverse=True))
            else:
                key, candidate = self._nearest(x, np.sort(ids))
                if key < best:
                    best, result = key, candidate
        if not np.isfinite(best[0]):
            raise ValueError("unresolved nearest triangle")
        return result


def sampled_error(points, faces, project):
    """One-sided output-to-reference distances at nodes, edge midpoints and centroids."""
    edges = np.unique(faces[:,[[0,1],[1,2],[0,2]]].reshape(-1,2), axis=0)
    groups = (points[np.unique(faces)], points[edges].mean(axis=1), points[faces].mean(axis=1))
    maxima = {}
    for name, group in zip(("vertices", "edge_midpoints", "centroids"), groups):
        if isinstance(project, TriangleProjector) and project._native is not None:
            y = project._native.project(group)
            maxima[name] = float(np.linalg.norm(y-group, axis=1).max(initial=0.))
            continue
        peak = 0.
        for x in group:
            y = np.asarray(project(x.copy()))
            if y.shape != (3,) or y.dtype.kind not in "iuf" or not np.isfinite(y).all():
                raise ValueError("invalid surface audit projection")
            peak = max(peak, float(np.linalg.norm(y-x)))
        maxima[name] = peak
    return dict(samples=sum(map(len, groups)), max_m=max(maxima.values()), maxima_m=maxima)
