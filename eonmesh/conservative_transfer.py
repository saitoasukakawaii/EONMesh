"""MOPT-33: conservative P0 transfer for verified nested Tet4 refinement.

This is deliberately not arbitrary remeshing or an EONSim restart writer.
"""
import numpy as np

from .quality import analyze


def nested_geometry(old_points, old_cells, old_regions, points, cells, regions, parent):
    """Check parent identity, material, containment and parent-volume coverage.

    The input is assumed to be a conforming nested refinement, not an
    arbitrary intersecting tetrahedral mesh. Neither analyze nor this check
    certifies global absence of self-intersection.
    """
    x, t, r, y, u, s, parent = map(np.asarray,
        (old_points, old_cells, old_regions, points, cells, regions, parent))
    old, new = analyze(x, t, r), analyze(y, u, s)
    if (parent.shape != (len(u),) or parent.dtype.kind not in "iu"
            or parent.min() < 0 or parent.max() >= len(t)
            or not np.array_equal(r[parent], s)):
        raise ValueError("invalid nested parent identity or material")
    # Invert each original simplex once, then check all child vertices in
    # barycentric coordinates. Bound temporary arrays on large meshes.
    vertices = x[t].astype(float)
    basis = np.transpose(vertices[:, 1:]-vertices[:, :1], (0, 2, 1))
    inverse = np.linalg.inv(basis)
    if not np.isfinite(inverse).all():
        raise ValueError("invalid source barycentric map")
    for start in range(0, len(u), 65536):
        end = min(start+65536, len(u))
        ids = parent[start:end]
        delta = y[u[start:end]]-vertices[ids, :1]
        bary = np.einsum("eij,evj->evi", inverse[ids], delta)
        bary = np.concatenate((1-bary.sum(axis=2, keepdims=True), bary), axis=2)
        if not np.isfinite(bary).all() or np.any(bary < -1e-10) or np.any(bary > 1+1e-10):
            raise ValueError("child lies outside its original parent")
    coverage = np.bincount(parent.astype(np.intp), weights=new.volumes, minlength=len(t))
    if not np.allclose(coverage, old.volumes, rtol=2e-10, atol=0):
        raise ValueError("nested children do not cover parent volumes")
    return old.volumes, new.volumes


def _field(values, n):
    a = np.asarray(values)
    if (a.ndim < 1 or a.shape[0] != n or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()):
        raise ValueError("expected finite scalar or component cell averages")
    return a.astype(float)


def prolong(values, parent, old_volume, new_volume, *, backend="python"):
    """Conservative piecewise-constant prolongation to validated children."""
    old_volume, new_volume, parent = _volumes(old_volume, new_volume, parent)
    a = _field(values, len(old_volume))
    if backend == "native":
        from .native import _remap
        b = _remap(parent, np.arange(len(parent)), new_volume, old_volume, new_volume,
                   np.ones(len(old_volume), int), np.ones(len(new_volume), int), a, 2e-10)
    elif backend == "python":
        b = a[parent].copy()
    else:
        raise ValueError("unknown transfer backend")
    _conservation(a, b, old_volume, new_volume, parent)
    return b


def restrict(values, parent, old_volume, new_volume, *, backend="python"):
    """Volume-weighted restriction of refined cell averages to their parents."""
    old_volume, new_volume, parent = _volumes(old_volume, new_volume, parent)
    b = _field(values, len(new_volume))
    if backend == "native":
        from .native import _remap
        a = _remap(np.arange(len(parent)), parent, new_volume, new_volume, old_volume,
                   np.ones(len(new_volume), int), np.ones(len(old_volume), int), b, 2e-10)
    elif backend == "python":
        weights = new_volume.reshape((-1,)+(1,)*(b.ndim-1))
        a = np.zeros((len(old_volume),)+b.shape[1:])
        np.add.at(a, parent, b*weights)
        a /= old_volume.reshape((-1,)+(1,)*(b.ndim-1))
    else:
        raise ValueError("unknown transfer backend")
    _conservation(a, b, old_volume, new_volume, parent)
    return a


def _volumes(old_volume, new_volume, parent):
    a,b,p = map(np.asarray,(old_volume,new_volume,parent))
    if (a.ndim != 1 or b.ndim != 1 or not len(a) or not len(b)
            or a.dtype.kind not in "iuf" or b.dtype.kind not in "iuf"
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or np.any(a <= 0) or np.any(b <= 0)
            or p.shape != b.shape or p.dtype.kind not in "iu" or p.min() < 0 or p.max() >= len(a)):
        raise ValueError("invalid conservative transfer volumes or parent IDs")
    coverage = np.bincount(p.astype(np.intp), weights=b, minlength=len(a))
    if not np.allclose(coverage,a,rtol=2e-10,atol=0):
        raise ValueError("parent volume coverage mismatch")
    return a.astype(float),b.astype(float),p.astype(np.intp)


def _conservation(a,b,av,bv,parent):
    dims=(1,)*(b.ndim-1)
    expected=a*av.reshape((-1,)+dims)
    actual=np.zeros_like(expected)
    magnitude=np.zeros_like(expected)
    contribution=b*bv.reshape((-1,)+dims)
    np.add.at(actual,parent,contribution)
    np.add.at(magnitude,parent,np.abs(contribution))
    if (not np.isfinite(expected).all() or not np.isfinite(actual).all()
            or not np.isfinite(magnitude).all()
            or np.any(np.abs(actual-expected) > 3e-10*np.maximum(magnitude,np.abs(expected)))):
        raise ValueError("cell-average transfer failed local conservation")
