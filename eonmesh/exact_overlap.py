"""Bounded rational half-space fallback for a pair of binary64 tetrahedra.

Topology, supporting faces and piece volumes are computed exactly for
the input floats. Normalized vertices are rounded to binary64 for
quadrature, so downstream moment and coverage checks remain necessary.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

import numpy as np


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
            a[0]*b[1]-a[1]*b[0])


def _halfspaces(t):
    out = []
    for i in range(4):
        p, q, r = (t[j] for j in range(4) if j != i)
        n = _cross(_sub(q, p), _sub(r, p))
        d = _dot(n, p)
        sign = _dot(n, t[i]) - d
        if not sign:
            raise ValueError("degenerate exact tetrahedron")
        if sign > 0:
            n, d = tuple(-v for v in n), -d
        out.append((n, d))
    return out


_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


@lru_cache(maxsize=512)
def _prepare_tet(key):
    """Immutable per-cell geometry on its own exact dyadic lattice."""
    ratios = [v.as_integer_ratio() for v in key]
    powers = [d.bit_length()-1 for _, d in ratios]
    shift = max(powers)
    values = [n << (shift-k) for (n, _), k in zip(ratios, powers)]
    anchor = tuple(values[:3])
    vertices = tuple(tuple(values[i+j]-anchor[j] for j in range(3))
                     for i in range(0, 12, 3))
    planes = tuple(_halfspaces(vertices))
    edges = tuple(_sub(vertices[j], vertices[i]) for i, j in _EDGES)
    return shift, anchor, vertices, planes, edges


def _prepared(t):
    # Exact binary64 coordinate values, not cell indices or mutable arrays.
    a = np.asarray(t, dtype=float)
    if a.shape != (4, 3) or not np.isfinite(a).all():
        raise ValueError("expected finite tetrahedron of shape (4,3)")
    return _prepare_tet(tuple(map(float, a.ravel())))


def _pair_lattice(left, right):
    a, b = _prepared(left), _prepared(right)
    shift = max(a[0], b[0])
    anchor = tuple(v << (shift-a[0]) for v in a[1])

    def lift(tet):
        k, o, vertices, planes, edges = tet
        factor = 1 << (shift-k)
        offset = _sub(tuple(v*factor for v in o), anchor)
        v = tuple(tuple(c*factor+d for c, d in zip(p, offset)) for p in vertices)
        # If q=factor*p+offset, n.q <= factor*d+n.offset.
        # Keep the normal and edge directions unscaled: positive scalar
        # multiples do not change exact separation or the face hull order.
        h = tuple((n, d*factor+_dot(n, offset)) for n, d in planes)
        return v, h, edges

    return lift(a), lift(b), anchor, shift


def _integer_vertices(left, right):
    """Represent all binary64 coordinates on one exact dyadic lattice."""
    a, b, _, _ = _pair_lattice(left, right)
    return a[0], b[0]


def _separated_axes(a, b, pa, pb, ea, eb):
    if (any(all(_dot(n, p) >= d for p in b) for n, d in pa)
            or any(all(_dot(n, p) >= d for p in a) for n, d in pb)):
        return True
    for u in ea:
        for v in eb:
            n = _cross(u, v)
            if not any(n):
                continue
            ap = [_dot(n, p) for p in a]
            bp = [_dot(n, p) for p in b]
            if max(ap) <= min(bp) or max(bp) <= min(ap):
                return True
    return False


def _separated_integer(left, right):
    """Certify no positive volume with exact face and edge-cross axes."""
    (a, pa, ea), (b, pb, eb), _, _ = _pair_lattice(left, right)
    return _separated_axes(a, b, pa, pb, ea, eb)


def _face_hull(vertices, ids, normal):
    # Dropping the dominant normal component is injective on this plane.
    drop = max(range(3), key=lambda k: abs(normal[k]))
    axes = [i for i in range(3) if i != drop]

    def xy(i):
        return tuple(vertices[i][k] for k in axes)

    def turn(i, j, k):
        a, b, c = xy(i), xy(j), xy(k)
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

    def chain(order):
        hull = []
        for i in order:
            while len(hull) >= 2 and turn(hull[-2], hull[-1], i) <= 0:
                hull.pop()
            hull.append(i)
        return hull

    order = sorted(ids, key=xy)
    return chain(order)[:-1] + chain(reversed(order))[:-1]


def intersection(left, right, origin, scale):
    """Return normalized vertices, faces, physical piece volumes and total.

    At most 56 triple-plane solves and eight planar face hulls; no Qhull,
    random perturbation, tolerance relaxation or unconstrained iteration.
    """
    (a, pa, ea), (b, pb, eb), anchor, shift = _pair_lattice(left, right)
    if _separated_axes(a, b, pa, pb, ea, eb):
        return None
    planes = pa + pb
    # Homogeneous integer Cramer numerators. Reject infeasible triples
    # before constructing any Fractions, and retain their exact active
    # supporting-plane masks instead of re-testing rational vertices.
    points = {}
    for (a, da), (b, db), (c, dc) in combinations(planes, 3):
        bc, ca, ab = _cross(b, c), _cross(c, a), _cross(a, b)
        det = _dot(a, bc)
        if not det:
            continue
        nums = tuple(da*x+db*y+dc*z for x, y, z in zip(bc, ca, ab))
        if det < 0:
            det, nums = -det, tuple(-v for v in nums)
        mask = 0
        for i, (n, d) in enumerate(planes):
            side = _dot(n, nums)-d*det
            if side > 0:
                break
            if side == 0:
                mask |= 1 << i
        else:
            # Convert accepted vertices back to the original physical
            # coordinates exactly. Common lattice origin is an integer.
            p = tuple(Fraction(v+o*det, det << shift) for v, o in zip(nums, anchor))
            points[p] = points.get(p, 0) | mask
    if len(points) < 4:
        return None
    vertices = sorted(points)
    # A planar intersection may have >=4 vertices; its volume is zero.
    center = tuple(sum(p[k] for p in vertices)/len(vertices) for k in range(3))
    faces, seen = [], set()
    for k, (n, _) in enumerate(planes):
        ids = [i for i, p in enumerate(vertices) if points[p] & (1 << k)]
        if len(ids) < 3:
            continue
        hull = _face_hull(vertices, ids, n)
        if len(hull) < 3:
            continue
        key = frozenset(hull)
        if key in seen:
            continue
        seen.add(key)
        faces.extend((hull[0], hull[j], hull[j+1]) for j in range(1, len(hull)-1))
    volumes = []
    for i, j, k in faces:
        a, b, c = (_sub(vertices[m], center) for m in (i, j, k))
        volumes.append(abs(_dot(a, _cross(b, c)))/6)
    volume = sum(volumes)
    if not volume:
        return None
    physical_volume = float(volume)
    origin = tuple(Fraction(float(v)) for v in origin)
    scale = Fraction(float(scale))
    normalized = np.array([tuple(float(v/scale) for v in _sub(p, origin)) for p in vertices])
    if not np.isfinite(physical_volume) or physical_volume <= 0 or not np.isfinite(normalized).all():
        raise ValueError("unrepresentable exact intersection volume or vertices")
    weights = np.asarray([float(v) for v in volumes])
    if not np.isfinite(weights).all() or any(v and w <= 0 for v, w in zip(volumes, weights)):
        raise ValueError("unrepresentable exact intersection piece volume")
    return normalized, np.asarray(faces, dtype=np.intp), weights, physical_volume
