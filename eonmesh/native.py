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


def nested_p1(old_points, old_cells, old_regions, points, cells, regions, parent, values):
    """Prolong continuous nodal fields after parent, moment and containment checks."""
    args = tuple(map(np.asarray, (old_points, old_cells, old_regions, points, cells,
                                  regions, parent)))
    v = np.asarray(values)
    if (v.ndim < 1 or not v.size or v.shape[0] != len(args[0])
            or v.dtype.kind not in "iuf" or not np.isfinite(v).all()):
        raise ValueError("expected finite source nodal field")
    ids, weights = core().nested(*args)
    result = core().interpolate(ids, weights, v.ravel(), v.size//len(v))
    return result.reshape((len(ids),)+v.shape[1:])


def _remap(i, j, weights, av, bv, ar, br, values, tol):
    if values.size == 0:
        raise ValueError("empty field")
    out = core().remap(i, j, weights, av, bv, ar, br, values.ravel(), values.size//len(values), tol)
    return out.reshape((len(bv),)+values.shape[1:])


def interface_loads(fluid, solid, traction, *, tolerance=1e-10):
    """Integrate a constant vector per fluid wall face, returning opposite solid loads."""
    from .config import WALL, INTERFACE
    ff = fluid.faces[fluid.tags == WALL]
    sf = solid.faces[solid.tags == INTERFACE]
    load = np.asarray(traction)
    a, b, pairs = core().transfer_load(fluid.points, ff, solid.points, sf, load, tolerance)
    # Independent face-centroid integration, including the moment about the origin.
    xyz = np.asarray(fluid.points, float)[ff]
    u, v = xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0]
    total = load * (.5*np.linalg.norm(np.cross(u, v), axis=1))[:, None]
    torque = np.cross(xyz.mean(axis=1), total)
    errors = []
    for positions, forces, sign in ((fluid.points, a, 1), (solid.points, b, -1)):
        for observed, expected, scale in (
                (forces, total, np.abs(total).sum()),
                (np.cross(positions, forces), torque,
                 np.abs(total).sum()*np.max(np.abs(xyz)))):
            err = np.abs(observed.sum(axis=0)-sign*expected.sum(axis=0)).max()
            if not np.isfinite(err) or not np.isfinite(scale) or err > 2e-11*scale:
                raise ValueError("interface force or moment mismatch")
            errors.append(float(err))
    return dict(fluid=a, solid=b, pairs=pairs, force_error=max(errors[::2]),
                moment_error=max(errors[1::2]))
