"""Continuous clearance for a polyline with linearly varying ball radius."""
import numpy as np

from .config import WALL
from .lumen_path import _boxes, _candidates, _dot, _integer


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _penetrates(triangle, start, end, r0, r1):
    """Exact sign test with all coordinates and radii in common integer units."""
    velocity = _sub(end, start)
    dr = r1-r0
    for i, origin in enumerate(triangle):
        delta = _sub(start, origin)
        # A*t^2 + 2*B*t + C is squared distance to this vertex
        # minus squared effective radius.
        a = _dot(velocity, velocity) - dr*dr
        b = _dot(delta, velocity) - r0*dr
        c = _dot(delta, delta) - r0*r0

        def hit(A, B, C, constraints=()):
            # Projection bounds are linear in t. At their endpoints the
            # closest point belongs to a lower-dimensional feature, tested
            # separately. Radius zero cannot be a strict penetration.
            candidates = [(0, 1), (1, 1)]
            if A > 0 and 0 < -B < A:
                candidates.append((-B, A))
            for n, d in candidates:
                if (r0*d + dr*n > 0 and A*n*n + 2*B*n*d + C*d*d < 0
                        and all(x*d + y*n >= 0 for x, y in constraints)):
                    return True
            return False

        if hit(a, b, c):
            return True
        u = _sub(triangle[(i+1)%3], origin)
        uu = _dot(u, u)
        x, y = _dot(delta, u), _dot(velocity, u)
        if hit(uu*a-y*y, uu*b-x*y, uu*c-x*x, ((x,y), (uu-x,-y))):
            return True
        if i == 0:
            # Project onto the triangle plane using the inverse Gram matrix.
            # Keep the positive determinant as a common denominator.
            v = _sub(triangle[2], origin)
            uv, vv = _dot(u, v), _dot(v, v)
            det = uu*vv - uv*uv
            if det <= 0:
                raise ValueError("degenerate wall triangle")
            z, w = _dot(delta, v), _dot(velocity, v)
            s0, s1 = vv*x-uv*z, vv*y-uv*w
            t0, t1 = uu*z-uv*x, uu*w-uv*y
            if hit(det*a-y*s1-w*t1, det*b-x*s1-z*t1, det*c-x*s0-z*t0,
                   ((s0,s1), (t0,t1), (det-s0-t0,-s1-t1))):
                return True
    return False


def audit_clearance(points, boundary, paths, radii, tolerance):
    """Reject any ball that exceeds wall clearance by more than tolerance."""
    faces = [tuple(map(int, face)) for face, tag in boundary.items() if tag == WALL]
    if not faces:
        raise ValueError("radius clearance requires a lumen wall")
    points = points.astype(float, copy=False)
    arrays = (points, *paths.values(), *radii.values(), np.asarray(tolerance))
    scale = max(float(v).as_integer_ratio()[1] for array in arrays for v in array.flat)
    vertices = [_integer(row, scale) for row in points]
    triangles = points[faces]
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    tree = _boxes(low, high, np.arange(len(faces)))
    tested = segments = 0
    for tag, path in paths.items():
        samples = radii[tag]
        for k, (a, b) in enumerate(zip(path, path[1:])):
            segments += 1
            r0, r1, tol = _integer((samples[k], samples[k+1], tolerance), scale)
            extent = max(samples[k], samples[k+1])
            if extent <= tolerance:
                continue
            start, end = _integer(a, scale), _integer(b, scale)
            # Round the broad phase outwards. The exact test subtracts
            # tolerance only after conversion to common integer units.
            with np.errstate(over="ignore"):
                lo = np.nextafter(np.minimum(a,b)-extent, -np.inf)
                hi = np.nextafter(np.maximum(a,b)+extent, np.inf)
            for i in _candidates(tree, lo, hi, low, high):
                tested += 1
                if tested > 2000000:
                    raise ValueError("radius clearance candidate budget exceeded")
                triangle = [vertices[j] for j in faces[i]]
                if _penetrates(triangle, start, end, r0-tol, r1-tol):
                    raise ValueError(f"outlet {tag} segment {k}: radius exceeds wall "
                                     f"clearance at triangle {faces[i]}")
    return dict(checked_segments=segments, candidate_pairs=tested,
                tolerance_m=tolerance, wall_triangles=len(faces))
