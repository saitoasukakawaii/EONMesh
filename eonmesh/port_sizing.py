"""Constrained remeshing of individual planar ports in recipe units."""

import numpy as np

from .schema import WALL, is_outlet, keys, number
from .surface_prep import _PLANAR_TOL, _cross, _orient, _simple

_EQUILATERAL = np.sqrt(3.0) / 4


def settings(cfg):
    keys(cfg, ("sizes",), ("max_faces",))
    sizes = cfg["sizes"]
    if not isinstance(sizes, dict) or not sizes:
        raise ValueError("port_sizing.sizes requires a nonempty mapping of port tags to sizes")
    targets = {}
    for key, value in sizes.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or key[0] == "0":
            raise ValueError("port_sizing keys must be canonical decimal port tags")
        tag = int(key)
        if tag != 1 and not is_outlet(tag):
            raise ValueError(f"port_sizing requires an inlet or outlet tag, got {tag}")
        targets[tag] = number(value, f"port_sizing.sizes[{tag}]")
    limit = cfg.get("max_faces", 500_000)
    if type(limit) is not int or not 1 <= limit <= 5_000_000:
        raise ValueError("port_sizing.max_faces must be an integer from 1 to 5000000")
    return targets, limit


def _rim(faces, wall_nodes):
    """Recover a single oriented boundary, including collinear seam vertices."""
    nodes, inverse = np.unique(faces, return_inverse=True)
    local = inverse.reshape(-1, 3)
    boundary = _orient(local, len(nodes))
    if not boundary or not np.array_equal(nodes[local], faces):
        raise ValueError("expected a consistently oriented open disk")
    start = min(boundary)
    loop = [start]
    while (nxt := boundary.pop(loop[-1])) != start:
        loop.append(nxt)
    rim = nodes[loop]
    if boundary or not np.array_equal(np.sort(rim), nodes[wall_nodes[nodes]]):
        raise ValueError("expected one closed port rim shared with the wall")
    return rim, nodes


def _triangulate(uv, limit):
    try:
        from igl.triangle import triangulate
    except ImportError as exc:
        raise ValueError("install eonmesh[surface] for port_sizing") from exc

    # A disk with n rim vertices and k interior ones has n-2+2k faces. Allow
    # one extra insertion to detect truncation by Triangle's Steiner limit.
    n = len(uv)
    edges = np.column_stack((np.arange(n), np.roll(np.arange(n), -1)))
    max_nodes = n + (limit - n + 2) // 2
    seeds = uv
    for attempt in range(3):
        if len(seeds) > max_nodes:
            raise ValueError("triangulated ports exceed port_sizing.max_faces")
        steiner = max_nodes - len(seeds) + 1
        planar, tri, *_ = triangulate(
            seeds, edges, np.empty((0, 2)), flags=f"pq25Ya{_EQUILATERAL:.14f}S{steiner}Q"
        )
        if len(tri) > limit or len(planar) > max_nodes:
            raise ValueError("triangulated ports exceed port_sizing.max_faces")
        if not len(tri) or not np.array_equal(planar[:n], uv):
            raise ValueError("triangulation did not retain the rim vertices")

        # On sparse rims (e.g. a square), every circumcenter may encroach on
        # a locked segment. Seed up to two rings of oversized face centroids.
        a, b, c = planar[tri.T]
        areas = _cross(b - a, c - a) / 2
        if attempt == 2 or areas.mean() <= 2 * _EQUILATERAL:
            break
        seeds = np.vstack((planar, ((a + b + c) / 3)[areas > 2 * _EQUILATERAL]))

    oriented = tri.copy()
    boundary = _orient(oriented, len(planar))
    if not np.array_equal(oriented, tri) or boundary != dict(edges.tolist()):
        raise ValueError("triangulation changed the oriented port rim")
    return planar[n:], tri


def _remesh(points, faces, wall_nodes, size, limit):
    rim, nodes = _rim(faces, wall_nodes)
    xyz = points[rim]
    center = xyz.mean(axis=0)
    scale = np.linalg.norm(np.ptp(xyz, axis=0))
    a, b, c = points[faces.T]
    normals = np.cross(b - a, c - a)
    area = np.linalg.norm(normals, axis=1).sum() / 2
    normal = normals.sum(axis=0)
    if not np.all(normals @ normal > 0):
        raise ValueError("folded or degenerate port")
    normal /= np.linalg.norm(normal)
    if np.max(np.abs((points[nodes] - center) @ normal)) > _PLANAR_TOL * scale:
        raise ValueError("non-planar port")

    # Choose the plane orientation from the input triangles, even for an inlet.
    x = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    x /= np.linalg.norm(x)
    axes = np.stack((x, np.cross(normal, x)))
    n = len(rim)
    if limit < n - 2 or size < np.sqrt(area / (_EQUILATERAL * limit)):
        raise ValueError("requested port resolution exceeds port_sizing.max_faces")
    uv = (xyz - center) @ axes.T
    _simple(uv / scale)
    # Scale coordinates so the area option never uses exponential notation.
    h = min(size, scale)
    interior, tri = _triangulate(uv / h, limit)
    extra = center + (interior * h) @ axes
    a, b, c = np.vstack((xyz, extra))[tri.T]
    cross = np.cross(b - a, c - a)
    twice = np.linalg.norm(cross, axis=1)
    after = twice.sum() / 2
    if np.any(cross @ normal <= 0) or not np.isclose(area, after, rtol=1e-8, atol=0):
        raise ValueError("triangulation changed port orientation or area")
    lengths = np.linalg.norm(np.stack((b - a, c - b, a - c)), axis=2)
    quality = 2 * np.sqrt(3) * twice / (lengths**2).sum(axis=0)
    report = {
        "target_size": size,
        "before_triangles": len(faces),
        "after_triangles": len(tri),
        "rim_vertices": n,
        "area_before": float(area),
        "area_after": float(after),
        "min_quality": float(quality.min()),
        "median_edge": float(np.median(lengths)),
    }
    return rim, extra, tri, report


def refine(points, faces, tags, cfg):
    """Replace only selected caps, then compact away superseded interior nodes."""
    sizes, limit = settings(cfg)
    points = np.asarray(points, dtype=float)
    faces, tags = np.asarray(faces), np.asarray(tags)
    keep = ~np.isin(tags, list(sizes))
    wall_nodes = np.zeros(len(points), dtype=bool)
    wall_nodes[faces[tags == WALL]] = True
    vertices, triangles, markers = [points], [faces[keep]], [tags[keep]]
    reports = {}
    offset = len(points)
    for tag, size in sorted(sizes.items()):
        cap = faces[tags == tag]
        if not len(cap):
            raise ValueError(f"port_sizing tag {tag} is absent from the surface")
        try:
            rim, extra, local, report = _remesh(points, cap, wall_nodes, size, limit)
        except ValueError as exc:
            raise ValueError(f"port_sizing tag {tag}: {exc}") from exc
        ids = np.concatenate((rim, np.arange(offset, offset + len(extra))))
        vertices.append(extra)
        triangles.append(ids[local])
        markers.append(np.full(len(local), tag, dtype=tags.dtype))
        reports[str(tag)] = report
        offset += len(extra)
        limit -= len(local)
    joined = np.vstack(triangles)
    used = np.zeros(offset, dtype=bool)
    used[joined] = True
    remap = np.cumsum(used, dtype=np.int64) - 1
    return np.vstack(vertices)[used], remap[joined], np.concatenate(markers), {"ports": reports}


def move_interiors(points, inner, faces, tags):
    """Harmonically extend prescribed rim displacements into the layer's end caps."""
    moved = inner.copy()
    cap = faces[tags != WALL]
    nodes, inverse = np.unique(cap, return_inverse=True)
    wall = np.zeros(len(points), dtype=bool)
    wall[faces[tags == WALL]] = True
    fixed = wall[nodes]
    if fixed.all():
        return moved

    import igl
    from scipy.sparse.linalg import spsolve

    # A cotangent Laplacian reproduces affine rim motion on a planar cap.
    laplace = igl.cotmatrix(points[nodes], inverse.reshape(-1, 3))
    rim = nodes[fixed]
    displacement = inner[rim] - points[rim]
    free = laplace[~fixed]
    delta = spsolve(free[:, ~fixed], -free[:, fixed] @ displacement)
    if not np.isfinite(delta).all():
        raise ValueError("cannot extend rim displacement to port interiors")
    moved[nodes[~fixed]] = points[nodes[~fixed]] + delta
    return moved
