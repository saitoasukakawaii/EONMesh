"""Independent swept-layer shell incidence, contact and original fill checks."""
import numpy as np

from .collision import check_intersections
from .layer_columns import reconstruct_columns


def _triangles(value, n, name):
    a = np.asarray(value)
    if (a.ndim != 2 or a.shape[1] != 3 or not len(a)
            or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n
            or np.any(np.diff(np.sort(a, axis=1), axis=1) == 0)):
        raise ValueError("invalid "+name+" triangle identities")
    return a.astype(np.intp, copy=False)


def _canonical(a):
    a = np.sort(a, axis=1)
    return a[np.lexsort(a.T[::-1])]


def audit_shells(points, wedges, wall, fluid_faces, *, layers):
    """Reconstruct actual wedge shell faces and check the same combined
    triangle complex used by the generation-stage CGAL contact gate.

    The exterior of the fluid (including its FSI wall) is provided once.
    Column order and point IDs may differ from the original mesher.
    This certifies the discrete shell contact gate, not all possible
    intersections of curved/swept volumes.
    """
    p = np.asarray(points)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all()):
        raise ValueError("invalid swept shell coordinates")
    w = np.asarray(wedges)
    wall = _triangles(wall, len(p), "outer wall")
    boundary = _triangles(fluid_faces, len(p), "fluid boundary")
    if (type(layers) is not int or not 1 <= layers <= 1000
            or len(wall)*(layers+1)+len(boundary) > 2000000):
        raise ValueError("invalid swept shell depth or reference audit work budget exceeded")
    col = reconstruct_columns(w, len(p), layers)
    if (not np.array_equal(np.sort(col[:, 0]), np.unique(wall))
            or len(np.unique(np.sort(wall, axis=1), axis=0)) != len(wall)
            or len(np.unique(np.sort(boundary, axis=1), axis=0)) != len(boundary)):
        raise ValueError("swept shell outer wall identities differ")
    # Every wall triangle is an actual fluid boundary triangle.
    if not {tuple(row) for row in np.sort(wall, axis=1)} <= {
            tuple(row) for row in np.sort(boundary, axis=1)}:
        raise ValueError("swept shell wall absent from fluid boundary")
    if len(w) != len(wall)*layers:
        raise ValueError("swept shell wedge count differs")
    index = np.full(len(p), -1, dtype=np.intp)
    index[col[:, 0]] = np.arange(len(col))
    local = index[wall]
    # Each wedge must span two consecutive whole-column levels. Compare
    # BOTH actual triangle sets at each level, not an imagined shell
    # obtained solely from column endpoints.
    level = np.full(len(p), -1, dtype=np.intp)
    level[col] = np.arange(layers+1)
    lo, hi = level[w[:, :3]], level[w[:, 3:]]
    if (np.any(lo < 1) or np.any(lo != lo[:, :1])
            or np.any(hi != lo[:, :1]-1)):
        raise ValueError("wedge spans inconsistent swept shell levels")
    counts = np.bincount(lo[:, 0], minlength=layers+1)
    if not np.all(counts[1:] == len(wall)):
        raise ValueError("wedge triangle incidence differs from swept shell")
    # Group once rather than scan every wedge again at each layer.
    order = np.argsort(lo[:, 0], kind="stable")
    shells = []
    for k in range(1, layers+1):
        lower = col[local, k]
        upper = col[local, k-1]
        group = w[order[(k-1)*len(wall):k*len(wall)]]
        if (not np.array_equal(_canonical(group[:, :3]), _canonical(lower))
                or not np.array_equal(_canonical(group[:, 3:]), _canonical(upper))):
            raise ValueError("wedge triangle incidence differs from swept shell")
        shells.append(lower)
    combined = np.vstack((*shells, boundary))
    check_intersections(p, combined, context="feedback swept layer shells")
    return dict(layer_shells=layers, shell_triangles=int(len(wall)*layers),
                fluid_boundary_triangles=int(len(boundary)),
                checked_triangles=int(len(combined)),
                actual_wedge_faces_verified=True, discrete_shell_contact_checked=True,
                global_volume_intersection_certificate=False)


def _closed_faces(faces, name):
    """Every undirected edge must occur twice, with opposite directions."""
    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
    forward = edges[:, 0] < edges[:, 1]
    if 2*np.count_nonzero(forward) != len(edges):
        raise ValueError("open or inconsistently oriented "+name)
    left = edges[forward]
    left = left[np.lexsort(left.T[::-1])]
    right = edges[~forward, ::-1]
    right = right[np.lexsort(right.T[::-1])]
    if (not np.array_equal(left, right)
            or np.any(np.all(left[1:] == left[:-1], axis=1))):
        raise ValueError("open, misoriented or nonmanifold edges in "+name)


def audit_fill(source_points, source_faces, source_tags, points, fluid_faces, fluid_tags,
               fluid_volumes):
    """Independently reconstruct the original tagged area and lumen volume.

    Both point arrays are SI. The positive fluid Tet4 volumes are already
    measured by the companion mesh analysis; the source volume is derived
    from its original oriented triangles. All relative comparisons use a
    single local coordinate scale, not a geometry-dependent absolute floor.
    """
    p, q = np.asarray(source_points), np.asarray(points)
    if (p.ndim != 2 or p.shape[1] != 3 or q.ndim != 2 or q.shape[1] != 3
            or p.dtype.kind not in "iuf" or q.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or not np.isfinite(q).all()):
        raise ValueError("invalid source fill coordinates")
    p, q = p.astype(float, copy=False), q.astype(float, copy=False)
    f = _triangles(source_faces, len(p), "source")
    g = _triangles(fluid_faces, len(q), "fluid boundary")
    t, u = np.asarray(source_tags), np.asarray(fluid_tags)
    v = np.asarray(fluid_volumes)
    if (t.shape != (len(f),) or u.shape != (len(g),)
            or t.dtype.kind not in "iu" or u.dtype.kind not in "iu"
            or np.any(t <= 0) or np.any(u <= 0)
            or set(t) != set(u) or v.ndim != 1 or not len(v)
            or v.dtype.kind not in "iuf" or not np.isfinite(v).all() or np.any(v <= 0)):
        raise ValueError("invalid source fill geometry or physical tags")
    _closed_faces(f, "source surface")
    _closed_faces(g, "fluid boundary")
    origin = p[f[0, 0]]
    x = p-origin
    scale = float(np.max(np.abs(x[np.unique(f)])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid source fill scale")
    x /= scale
    y = (q-origin)/scale
    a, b, c = x[f].transpose(1, 0, 2)
    expected = float(np.einsum("ij,ij->", a, np.cross(b, c))/6)
    measured = float(np.sum(v/scale/scale/scale))
    if (not np.isfinite([expected, measured]).all() or expected <= 0
            or not np.isclose(measured, expected, rtol=1e-6, atol=0)):
        raise ValueError("feedback fluid tetrahedra do not fill the original lumen volume")

    def area(z, tri):
        a, b, c = z[tri].transpose(1, 0, 2)
        return .5*np.linalg.norm(np.cross(b-a, c-a), axis=1)
    source_area, actual_area = area(x, f), area(y, g)
    if np.any(source_area <= 0) or np.any(actual_area <= 0):
        raise ValueError("degenerate fill triangle")

    def centroid(z, tri, weights):
        centers = z[tri].mean(axis=1)
        return np.average(centers, axis=0, weights=weights)

    errors = {}
    for tag in sorted(set(map(int, t))):
        prior = float(source_area[t == tag].sum())
        after = float(actual_area[u == tag].sum())
        if (not np.isfinite([prior, after]).all() or prior <= 0
                or not np.isclose(after, prior, rtol=1e-6, atol=0)):
            raise ValueError("feedback tagged boundary area differs from original lumen")
        # Integrate linear coordinates exactly on each triangle so a
        # different subdivision of the same planar port is admissible.
        before_center = centroid(x, f[t == tag], source_area[t == tag])
        after_center = centroid(y, g[u == tag], actual_area[u == tag])
        if not np.allclose(before_center, after_center, rtol=0, atol=1e-6):
            raise ValueError("feedback tagged boundary centroid differs from original lumen")
        errors[str(tag)] = after/prior-1.
    return dict(relative_fluid_volume_error=measured/expected-1.,
                relative_tagged_area_errors=errors, relative_tolerance=1e-6,
                original_fill_verified=True)
