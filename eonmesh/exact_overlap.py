"""Bounded rational half-space fallback for a pair of binary64 tetrahedra.

Topology, supporting faces and piece volumes are computed exactly for
the input floats. Normalized vertices are rounded to binary64 for
quadrature, so downstream moment and coverage checks remain necessary.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import gcd, lcm

import numpy as np


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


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


_EDGES = tuple(combinations(range(4), 2))


@lru_cache(maxsize=512)
def _prepare_tet(key):
    """Immutable per-cell geometry on its own exact dyadic lattice."""
    ratios = [v.as_integer_ratio() for v in key]
    powers = [d.bit_length() - 1 for _, d in ratios]
    shift = max(powers)
    values = [n << (shift - k) for (n, _), k in zip(ratios, powers)]
    anchor = tuple(values[:3])
    vertices = tuple(tuple(values[i + j] - anchor[j] for j in range(3)) for i in range(0, 12, 3))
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
    anchor = tuple(v << (shift - a[0]) for v in a[1])

    def lift(tet):
        k, o, vertices, planes, edges = tet
        factor = 1 << (shift - k)
        offset = _sub(tuple(v * factor for v in o), anchor)
        v = tuple(tuple(c * factor + d for c, d in zip(p, offset)) for p in vertices)
        # If q=factor*p+offset, n.q <= factor*d+n.offset.
        # Keep the normal and edge directions unscaled: positive scalar
        # multiples do not change exact separation or the face hull order.
        h = tuple((n, d * factor + _dot(n, offset)) for n, d in planes)
        return v, h, edges

    return lift(a), lift(b), anchor, shift


def _integer_vertices(left, right):
    """Represent all binary64 coordinates on one exact dyadic lattice."""
    a, b, _, _ = _pair_lattice(left, right)
    return a[0], b[0]


def face_separator(old, new, old_volume, new_volume):
    """Make a bounded, search-local exact supporting-plane filter for AABB pairs.

    The smallest nonzero binary64 exponent bounds the lattice shift for
    every coordinate. Converting the cell planes to this common frame
    once avoids repeated shifts for neighboring AABB candidates.
    """

    def shift_bound(cells):
        least = np.inf
        for start in range(0, len(cells), 8192):
            values = np.abs(cells[start : start + 8192])
            least = min(least, values.min(where=values > 0, initial=np.inf))
        return min(1074, max(0, 53 - int(np.frexp(least)[1])))

    shift = max(shift_bound(old), shift_bound(new))

    def cache(cells):
        @lru_cache(maxsize=1024)
        def cell(i):
            t = cells[i]
            k, o, vertices, planes, _ = _prepared(t)
            bits = shift - k
            world = tuple(
                tuple((z + v) << bits for z, v in zip(p, o, strict=True)) for p in vertices
            )
            half = tuple((n, (d + _dot(n, o)) << bits) for n, d in planes)
            return world, half, float(np.ptp(t, axis=0).max())

        return cell

    left, right = cache(old), cache(new)
    safe_a, safe_b = 100 * np.cbrt(old_volume), 100 * np.cbrt(new_volume)

    def outside(planes, points):
        return any(all(_dot(n, p) >= d for p in points) for n, d in planes)

    def separated(i, j):
        a, pa, h = left(i)
        b, pb, k = right(j)
        # Preserve the ordinary conditioning checks on thin cells and
        # extreme scale ratios. AABB overlap bounds the joint span by h+k.
        # V >= 1e-6 (h+k)^3 bounds cond by 27 (h+k)^3 / (6 V).
        if h + k > min(safe_a[i], safe_b[j]):
            return False
        return outside(pa, b) or outside(pb, a)

    return separated


def _separated_axes(a, b, pa, pb, ea, eb):
    if any(all(_dot(n, p) >= d for p in b) for n, d in pa) or any(
        all(_dot(n, p) >= d for p in a) for n, d in pb
    ):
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
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def chain(order):
        hull = []
        for i in order:
            while len(hull) >= 2 and turn(hull[-2], hull[-1], i) <= 0:
                hull.pop()
            hull.append(i)
        return hull

    order = sorted(ids, key=xy)
    return chain(order)[:-1] + chain(reversed(order))[:-1]


def _cut_edges(vertices, planes, own, other, points):
    """Insert the vertices of one tetrahedron lying inside the other, and
    the strict crossings of its six edges with the four other planes.

    In 3D at least three linearly independent planes meet at an extreme
    point. Either three are from one operand (a corner), or two are (an
    edge). Endpoints on a plane and coincident edges need no division.
    """
    signs = [tuple(_dot(n, p) - d for n, d in planes) for p in vertices]
    if any(all(x >= 0 for x in column) for column in zip(*signs, strict=True)):
        return False

    def add(coords, denom, own_mask, distances):
        common = gcd(denom, *coords)
        key = tuple(v // common for v in coords) + (denom // common,)
        opposite = sum(1 << i for i, s in enumerate(distances) if not s)
        mask = (own_mask << own) | (opposite << other)
        points[key] = points.get(key, 0) | mask

    for i, values in enumerate(signs):
        if max(values) <= 0:
            add(vertices[i], 1, 15 ^ (1 << i), values)
    for i, j in _EDGES:
        a, b = signs[i], signs[j]
        if any(u > 0 and v > 0 for u, v in zip(a, b, strict=True)):
            continue
        for u, v in zip(a, b, strict=True):
            if not (u < 0 < v or v < 0 < u):
                continue
            m, n = abs(v), abs(u)
            sides = tuple(m * s + n * t for s, t in zip(a, b, strict=True))
            if max(sides) <= 0:
                coords = tuple(m * s + n * t for s, t in zip(vertices[i], vertices[j], strict=True))
                add(coords, m + n, 15 ^ (1 << i) ^ (1 << j), sides)
    return True


def _pieces(points, planes, anchor, shift, origin, scale):
    """Use a single exact lattice until rounding the normalized output.

    A convex intersection has at most eight faces and twelve vertices.
    The integer multiplier clears every positive vertex denominator. The
    centroid needs one additional factor, the number of vertices.
    """
    common = lcm(*(key[3] for key in points))
    masks = {tuple(v * (common // key[3]) for v in key[:3]): mask for key, mask in points.items()}
    vertices = sorted(masks)
    faces, seen = [], set()
    for k, (n, _) in enumerate(planes):
        ids = [i for i, p in enumerate(vertices) if masks[p] & (1 << k)]
        if len(ids) < 3:
            continue
        hull = _face_hull(vertices, ids, n)
        if len(hull) < 3:
            continue
        key = frozenset(hull)
        if key in seen:
            continue
        seen.add(key)
        faces.extend((hull[0], hull[j], hull[j + 1]) for j in range(1, len(hull) - 1))
    count = len(vertices)
    center = tuple(map(sum, zip(*vertices, strict=True)))
    rays = [tuple(count * x - y for x, y in zip(p, center, strict=True)) for p in vertices]
    determinants = [abs(_dot(rays[i], _cross(rays[j], rays[k]))) for i, j, k in faces]
    numerator = sum(determinants)
    if not numerator:
        return None
    unit = common << shift
    denominator = 6 * (count * unit) ** 3
    volume = numerator / denominator
    weights = np.asarray([v / denominator for v in determinants])
    if not np.isfinite(weights).all() or any(
        v and w <= 0 for v, w in zip(determinants, weights, strict=True)
    ):
        raise ValueError("unrepresentable exact intersection piece volume")
    # Subtract the original binary64 origin before conversion to double.
    offset = tuple(Fraction(float(z)) for z in origin)
    scale = Fraction(float(scale))
    factor = [
        (o * common * offset[k].denominator - unit * offset[k].numerator, offset[k].denominator)
        for k, o in enumerate(anchor)
    ]
    normalized = np.array(
        [
            [
                ((v * d + b) * scale.denominator) / (unit * d * scale.numerator)
                for v, (b, d) in zip(p, factor, strict=True)
            ]
            for p in vertices
        ]
    )
    if not np.isfinite(volume) or volume <= 0 or not np.isfinite(normalized).all():
        raise ValueError("unrepresentable exact intersection volume or vertices")
    return normalized, np.asarray(faces, dtype=np.intp), weights, volume


def intersection(left, right, origin, scale):
    """Return normalized vertices, faces, physical piece volumes and total.

    At most 48 edge/plane crossings and eight planar face hulls. All
    classifications use the original binary64 coordinates exactly.
    """
    (a, pa, _), (b, pb, _), anchor, shift = _pair_lattice(left, right)
    points = {}
    if (
        not _cut_edges(a, pb, 0, 4, points)
        or not _cut_edges(b, pa, 4, 0, points)
        or len(points) < 4
    ):
        return None
    return _pieces(points, pa + pb, anchor, shift, origin, scale)
