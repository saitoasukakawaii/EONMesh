"""Strictly convex octahedral Tet4 4-to-4 edge swaps (geometry only)."""
import numpy as np


def edge_ring(cells):
    """Return common edge and deterministic four-cycle, or None.

    Exactly four distinct tetrahedra must share one edge. Their four
    opposite edges must form a simple cycle on four other vertices.
    """
    t = np.asarray(cells)
    if t.shape != (4, 4) or t.dtype.kind not in "iu":
        return None
    rows = [set(map(int, row)) for row in t]
    if any(len(row) != 4 for row in rows):
        return None
    common = set.intersection(*rows)
    if len(common) != 2 or len(set.union(*rows)) != 6:
        return None
    edges = [tuple(sorted(row-common)) for row in rows]
    if len(set(edges)) != 4:
        return None
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if len(adj) != 4 or any(len(v) != 2 for v in adj.values()):
        return None
    start = min(adj)
    cycle = [start, min(adj[start])]
    for _ in range(2):
        next_node = next(v for v in adj[cycle[-1]] if v != cycle[-2])
        if next_node in cycle:
            return None
        cycle.append(next_node)
    if start not in adj[cycle[-1]]:
        return None
    return tuple(sorted(common)), tuple(cycle)


def _strictly_convex(points, old):
    """Certify the eight outward triangles as strict supporting facets.

    Scale the local coordinates before testing signed plane distances.
    Reject coplanar, nonconvex and uncertain cavities rather than treating
    a matching total volume as proof of a valid retriangulation.
    """
    from .cavity import _local

    ids, inverse = np.unique(old.ravel(), return_inverse=True)
    if len(ids) != 6:
        return False
    x = np.asarray(points, dtype=float)[ids]
    x = x-x[0]
    scale = float(np.max(np.abs(x)))
    if not np.isfinite(scale) or scale <= 0:
        return False
    x /= scale
    try:
        _, faces = _local(x, inverse.reshape(4, 4))
    except (ValueError, FloatingPointError):
        return False
    if len(faces) != 8:
        return False
    for face in faces:
        a, b, c = x[list(face)]
        n = np.cross(b-a, c-a)
        norm = np.linalg.norm(n)
        other = sorted(set(range(6))-set(face))
        distances = (x[other]-a)@n
        if (not np.isfinite(norm) or norm <= 0
                or not np.isfinite(distances).all()
                or np.any(distances >= -1e-10*norm)):
            return False
    return True


def alternatives(points, old):
    """Yield both deterministic alternate octahedron diagonals.

    The input cavity has a strictly convex common boundary; no general
    nonconvex polyhedron retriangulation is attempted. The caller must
    check that the new diagonal does not occur outside the cavity and
    run the original oriented-boundary, volume and quality checks.
    """
    from .cavity import oriented

    old = np.asarray(old)
    ring = edge_ring(old)
    if ring is None or old.min() < 0 or old.max() >= len(points):
        return []
    if not _strictly_convex(points, old):
        return []
    (d, e), (a, b, c, f) = ring
    result = []
    for axis, cycle in (((a, c), (d, b, e, f)),
                        ((b, f), (d, a, e, c))):
        cells = [[*axis, cycle[i], cycle[(i+1)%4]] for i in range(4)]
        result.append((tuple(sorted(axis)), oriented(points, cells)))
    return result


def verify_swap(points, old, new):
    """Validate the geometric/combinatorial swap; return old/new edges.

    Outside-cavity incidence and quality are verified separately by the
    caller. This routine never reruns a global improvement search.
    """
    def canonical(t):
        return sorted(tuple(row) for row in np.sort(t, axis=1).tolist())

    new_ring = edge_ring(new)
    old_ring = edge_ring(old)
    if new_ring is None or old_ring is None:
        raise ValueError("invalid octahedral flip ring")
    for edge, candidate in alternatives(points, old):
        if new_ring[0] == edge and canonical(candidate) == canonical(new):
            return old_ring[0], edge
    raise ValueError("invalid strictly convex octahedral flip")
