"""Contact checks for a triangle complex using libigl's CGAL broad/narrow phases."""

import numpy as np


class TriangleContactError(ValueError):
    """Invalid contact identified by the collision backend or identity checks.

    Indices refer to the exact input triangle array. Inheriting ValueError
    preserves the existing public failure contract and message.
    """
    def __init__(self, context, i, j):
        self.context = context
        self.triangles = tuple(sorted((int(i), int(j))))
        a, b = self.triangles
        super().__init__(f"{context}: intersection or contact between triangles {a} and {b}")


def check_intersections(points, faces, context="surface", *, stable=False):
    """Raise ValueError for the first invalid triangle pair, with zero-based indices.

    Pass global vertex IDs and only one copy of shared interface faces. Adjacent
    triangles may meet exactly on their common edge or vertex. Touching between
    disconnected pieces (including duplicated vertex coordinates) is invalid.
    """
    try:
        from igl.copyleft.cgal import remesh_self_intersections
    except ImportError as exc:
        raise ValueError("surface collision checks require libigl with CGAL support") from exc

    vertices = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(faces)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not np.isfinite(vertices).all()
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or not len(triangles)
        or triangles.dtype.kind not in "iu"
        or triangles.min() < 0
        or triangles.max() >= len(vertices)
    ):
        raise ValueError(f"{context}: invalid triangle complex")
    triangles = np.ascontiguousarray(triangles, dtype=np.int64)

    def contact(i, j):
        raise TriangleContactError(context, i, j)

    a, b, c = vertices[triangles.T]
    area = np.cross(b - a, c - a)
    bad = ~np.isfinite(area).all(axis=1) | ~np.any(area != 0, axis=1)
    if np.any(bad):
        raise ValueError(f"{context}: degenerate triangle {bad.argmax()}")

    # CGAL may treat identical coordinates as a shared simplex even when the
    # connectivity is distinct. Explicitly detect those contacts and duplicate faces.
    ids, first = np.unique(triangles, return_index=True)
    coords = vertices[ids]
    order = np.lexsort(coords.T)
    same = np.all(coords[order[1:]] == coords[order[:-1]], axis=1)
    if same.any():
        i, j = order[same.argmax() : same.argmax() + 2]
        contact(first[i] // 3, first[j] // 3)
    keys = np.sort(triangles, axis=1)
    order = np.lexsort(keys.T)
    same = np.all(keys[order[1:]] == keys[order[:-1]], axis=1)
    if same.any():
        contact(*order[same.argmax() : same.argmax() + 2])

    # detect_only avoids any rounding or geometric changes during remeshing.
    pairs = remesh_self_intersections(vertices, triangles, detect_only=True, first_only=True)[2]
    if len(pairs):
        if stable:
            # CGAL's first pair depends on traversal order. For replayable
            # decisions, find the earliest intersecting prefix, then the
            # earliest partner of its last face. Bound memory even when
            # the rejected surface has quadratically many contacts.
            def intersects(f):
                return len(remesh_self_intersections(
                    vertices, f, detect_only=True, first_only=True)[2]) > 0

            lo, hi = 0, int(max(pairs[0]))
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if intersects(triangles[:mid+1]):
                    hi = mid
                else:
                    lo = mid
            last = hi
            lo, hi = -1, last - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if intersects(np.vstack((triangles[:mid+1], triangles[last]))):
                    hi = mid
                else:
                    lo = mid
            contact(hi, last)
        contact(*pairs[0])
