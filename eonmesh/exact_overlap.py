"""Bounded rational half-space fallback for a pair of binary64 tetrahedra.

Topology, supporting faces and piece volumes are computed exactly for
the input floats. Normalized vertices are rounded to binary64 for
quadrature, so downstream moment and coverage checks remain necessary.
"""
from fractions import Fraction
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
    def exact(t):
        return [tuple(Fraction(float(v)) for v in row) for row in t]

    a, b = exact(left), exact(right)
    pa, pb = _halfspaces(a), _halfspaces(b)
    # A supporting face is an exact zero-volume certificate if all
    # vertices of the other tetrahedron are on or outside that face.
    if (any(all(_dot(n, p) >= d for p in b) for n, d in pa)
            or any(all(_dot(n, p) >= d for p in a) for n, d in pb)):
        return None
    planes = pa + pb
    points = set()
    for (a, da), (b, db), (c, dc) in combinations(planes, 3):
        bc, ca, ab = _cross(b, c), _cross(c, a), _cross(a, b)
        det = _dot(a, bc)
        if not det:
            continue
        p = tuple((da*x+db*y+dc*z)/det for x, y, z in zip(bc, ca, ab))
        if all(_dot(n, p) <= d for n, d in planes):
            points.add(p)
    if len(points) < 4:
        return None
    vertices = sorted(points)
    # A planar intersection may have >=4 vertices; its volume is zero.
    center = tuple(sum(p[k] for p in vertices)/len(vertices) for k in range(3))
    faces, seen = [], set()
    for n, d in planes:
        ids = [i for i, p in enumerate(vertices) if _dot(n, p) == d]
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
