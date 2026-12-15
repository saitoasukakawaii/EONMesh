"""Explicit, optional C++20 kernels. Pure Python installation stays independent."""
import numpy as np


def core():
    try:
        import _eonmesh
    except ImportError as exc:
        raise ImportError("build the EONMesh extension with pip install ./native") from exc
    return _eonmesh


def topology(points, cells, regions):
    """Return vertex offsets, incident cell IDs and opposite-face neighbors (-1 outside)."""
    p, t, r = map(np.asarray, (points, cells, regions))
    return core().analyze(p, t, r, True, 0.)[5:]


def editor(points, cells, regions, *, protected_nodes=(), tags=None, max_star=4096):
    """Create an isolated Tet4 editing session. Tags follow Analysis.faces order."""
    def ids(values):
        a = np.asarray(values)
        if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
            raise ValueError("expected one-dimensional integer IDs")
        return a if a.size else np.empty(0, dtype=np.int64)
    if type(max_star) is not int or not 1 <= max_star <= 100000:
        raise ValueError("invalid local star budget")
    p, t, r = map(np.asarray, (points, cells, regions))
    labels = ids(()) if tags is None else ids(tags)
    if tags is not None and not len(labels):
        raise ValueError("empty tag vector")
    return core().Editor(p, t, r, ids(protected_nodes), labels, max_star)


def extrude(points, faces, inward, *, layers, growth=1.):
    """Sweep outward wall triangles along full wall-to-core displacement vectors."""
    from .layers import fractions
    fractions(layers, growth)
    p, f, d = map(np.asarray, (points, faces, inward))
    return core().extrude(p, f, d, layers, growth)


def elevate(points, cells, regions):
    """Add one shared straight midside node per edge, retaining input cell order."""
    return core().elevate(*map(np.asarray, (points, cells, regions)))


def _metrics(points, tensors):
    from .metric import _spd
    m = np.asarray(tensors)
    if m.shape != (len(points), 3, 3) or m.dtype.kind not in "iuf":
        raise ValueError("expected a real 3x3 metric per point")
    m = m.astype(float, copy=False)
    _spd(m)
    return m.reshape(-1, 9)


def metric_lengths(points, tensors, edges):
    """Evaluate sqrt(dx.T @ ((M0+M1)/2) @ dx) in edge order."""
    p = np.asarray(points)
    return core().lengths(p, _metrics(p, tensors), np.asarray(edges))


def refine_metric(points, cells, regions, tensors, *, marked=None, threshold=1.,
                  max_edges=1000, min_quality=.01, edge_policy="interior"):
    """One deterministic pass of disjoint, conforming metric edge bisections."""
    from .refine import settings
    from .config import number
    cfg = settings(dict(max_edges=max_edges, min_quality=min_quality, edge_policy=edge_policy))
    p, t, r = map(np.asarray, (points, cells, regions))
    ids = np.arange(len(t)) if marked is None else np.asarray(marked)
    return core().adapt(p, t, r, _metrics(p, tensors), ids, number(threshold, "threshold"),
                        cfg["max_edges"], cfg["min_quality"], cfg["edge_policy"])
