"""Conforming surface refinement from normal variation and local caliber."""

import heapq
from collections import defaultdict

import numpy as np

from . import surface_centerline
from .schema import WALL, keys, number


def settings(cfg):
    keys(
        cfg,
        ("min_size", "max_size"),
        ("angle_deg", "gradation", "max_faces", "centerline", "proximity", "flip_passes", "remesh"),
    )
    lo = number(cfg["min_size"], "surface min_size")
    hi = number(cfg["max_size"], "surface max_size")
    angle = number(cfg.get("angle_deg", 20), "surface angle_deg")
    grad = number(cfg.get("gradation", 0.5), "surface gradation")
    cap = cfg.get("max_faces", 500000)
    passes = cfg.get("flip_passes", 0)
    if type(passes) is not int or not 0 <= passes <= 20:
        raise ValueError("surface flip_passes must be in [0,20]")
    if (
        lo > hi
        or not 0 < angle <= 90
        or not 0 < grad <= 1
        or type(cap) is not int
        or not 4 <= cap <= 5000000
    ):
        raise ValueError("invalid surface sizing controls")
    if "remesh" in cfg:
        from .surface_remesh import settings as remesh_settings

        remesh_settings(cfg["remesh"])
    if "centerline" in cfg:
        surface_centerline.settings(cfg["centerline"])
    if "proximity" in cfg:
        spec = cfg["proximity"]
        keys(spec, ("samples_per_gap",), ("min_cosine", "method", "max_pairs"))
        method = spec.get("method", "centroid")
        limit = spec.get("max_pairs", 2_000_000)
        if (
            method not in ("centroid", "overlap")
            or type(limit) is not int
            or not 1 <= limit <= 100_000_000
            or ("max_pairs" in spec and method != "overlap")
        ):
            raise ValueError("invalid proximity method or overlap pair budget")
        if (
            number(spec["samples_per_gap"], "samples_per_gap") < 1
            or number(spec.get("min_cosine", 0.5), "min_cosine") > 1
        ):
            raise ValueError("invalid proximity controls")
    return lo, hi, np.deg2rad(angle), grad, cap


def targets(points, faces, tags, cfg):
    """Return graded size limits at the input vertices in recipe units."""
    return _initial(points, np.asarray(faces), np.asarray(tags), cfg, settings(cfg))[0]


def _proximity(points, faces, tags, h, spec, lo, report=None):
    """Cast inward rays from wall centroids. Caps and oblique first hits occlude."""
    import igl

    ids = np.flatnonzero(tags == WALL)
    if not len(ids):
        raise ValueError("proximity requires a wall tagged 3")
    f = np.asarray(faces, dtype=np.int64)
    x = np.asarray(points, dtype=float)
    scale = np.ptp(x, axis=0).max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid surface scale")
    x = (x - x[0]) / scale
    a, b, c = x[f.T]
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    tree = igl.AABB()
    tree.init(x, f)
    cosine = spec.get("min_cosine", 0.5)
    for start in range(0, len(ids), 8192):
        batch = ids[start : start + 8192]
        origins = x[f[batch]].mean(axis=1)
        hits = tree.intersect_ray(x, f, origins, -normal[batch])
        for i, ray in zip(batch, hits):
            first = min(((t, j) for j, t, _, _ in ray if j != i and t > 0), default=None)
            if first is None:
                continue
            _, j = first
            dot = -normal[i] @ normal[j]
            if tags[j] != WALL or dot < cosine or np.any(f[i, :, None] == f[j]):
                continue
            # Recompute the ray-plane intersection in double precision.
            distance = ((a[j] - (a[i] + b[i] + c[i]) / 3) @ normal[j]) * scale / dot
            if distance > 0:
                pair = f[[i, j]]
                h[pair] = np.minimum(h[pair], max(lo, distance / spec["samples_per_gap"]))
    if spec.get("method") == "overlap":
        from .surface_gap import constrain

        constrain(tree, x, f, normal, ids, h, spec, lo, scale, report)


def _initial(points, faces, tags, cfg, controls, report=None):
    """Combine the curvature proxy theta / dual centroid distance with caliber.

    The curvature proxy alone cannot detect nearby nonadjacent walls.
    Optional proximity samples opposing facets on the supplied PLC.
    """
    lo, hi, angle, grad, _ = controls
    points = np.asarray(points, dtype=float)
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    length = np.linalg.norm(normals, axis=1)
    if not np.isfinite(length).all() or np.any(length <= 0):
        raise ValueError("degenerate surface sizing face")
    normals /= length[:, None]
    cent = (a + b + c) / 3
    incidence = defaultdict(list)
    for i, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            incidence[min(u, v), max(u, v)].append(i)
    if any(len(ids) != 2 for ids in incidence.values()):
        raise ValueError("surface sizing requires a closed manifold PLC")
    h = np.full(len(points), hi)
    field = None
    if "centerline" in cfg:
        field = surface_centerline.WallSizing(points, faces, tags, cfg)
        ids = np.unique(faces[tags == WALL])
        h[ids] = field.sample(points[ids])
    edges = []
    for (u, v), ids in incidence.items():
        i, j = ids
        length = float(np.linalg.norm(points[u] - points[v]))
        edges.append((u, v, length))
        theta = np.arctan2(
            np.linalg.norm(np.cross(normals[i], normals[j])),
            np.clip(normals[i] @ normals[j], -1, 1),
        )
        if tags[i] != tags[j]:
            # At a port rim, the angle to the cap is not wall curvature.
            # Preserve the legacy seam policy for curvature-only recipes.
            value = lo if field is None and "proximity" not in cfg else hi
        elif theta > 1e-10:
            value = np.clip(angle * np.linalg.norm(cent[i] - cent[j]) / theta, lo, hi)
        else:
            value = hi
        h[u] = min(h[u], value)
        h[v] = min(h[v], value)
    # With footprint sampling, a coarse face can span both a narrow throat
    # and a wide chamber. Only its non-gap controls transfer to child faces.
    baseline = h.tolist() if cfg.get("proximity", {}).get("method") == "overlap" else None
    if "proximity" in cfg:
        _proximity(points, faces, tags, h, cfg["proximity"], lo, report)
    _grade(h, edges, grad)
    return h, field, baseline


def _grade(h, edges, grad):
    # Multi-source Dijkstra: h(v)<=h(u)+gradation*length(u,v).
    adj = defaultdict(list)
    for u, v, length in edges:
        adj[u].append((v, length))
        adj[v].append((u, length))
    heap = [(float(x), i) for i, x in enumerate(h)]
    heapq.heapify(heap)
    while heap:
        size, u = heapq.heappop(heap)
        if size != h[u]:
            continue
        for v, length in adj[u]:
            candidate = size + grad * length
            if candidate < h[v]:
                h[v] = candidate
                heapq.heappush(heap, (candidate, v))


def _wall_midpoints(xyz, faces, tags, field):
    """Detect narrow sections even when a coarse edge spans a local constriction."""
    wall = faces[tags == WALL]
    edges = np.vstack((wall[:, :2], wall[:, 1:], wall[:, ::2]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = np.asarray(xyz)[edges.T]
    # Edges shorter than the lower bound cannot require a split.
    keep = np.linalg.norm(a - b, axis=1) > field.low
    edges, a, b = edges[keep], a[keep], b[keep]
    return dict(zip(map(tuple, edges.tolist()), field.sample((a + b) * 0.5)))


def _triangle_scores(points, faces):
    a, b, c = points[faces.T]
    length2 = np.sum((b - a) ** 2 + (c - b) ** 2 + (a - c) ** 2, axis=1)
    ratio = 2 * np.sqrt(3) * np.linalg.norm(np.cross(b - a, c - a), axis=1) / length2
    return dict(min=float(ratio.min()), median=float(np.median(ratio)))


def _flip(points, faces, tags, size, passes, grad, field=None, report=None):
    """Independent coplanar flips before meshing either side of the PLC."""
    result = faces.copy()
    flips = 0
    for _ in range(passes):
        adjacent = {}
        for i, (a, b, c) in enumerate(result.tolist()):
            for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                adjacent.setdefault((min(u, v), max(u, v)), []).append((i, u, v, w))
        candidates = []
        for sides in adjacent.values():
            if len(sides) != 2:
                continue
            (i, u, v, a), (j, y, x, b) = sides
            if (
                x != u
                or y != v
                or tags[i] != tags[j]
                or a == b
                or (min(a, b), max(a, b)) in adjacent
            ):
                continue
            candidates.append((i, j, u, v, a, b))
        if not candidates:
            break
        i, j, u, v, a, b = np.asarray(candidates).T
        length = np.linalg.norm(points[a] - points[b], axis=1)
        good = (length <= np.minimum(size[a], size[b]) * (1 + 1e-12)) & (
            np.abs(size[a] - size[b]) <= grad * length * (1 + 1e-12)
        )
        if field is not None:
            wall = tags[i] == WALL
            if wall.any():
                limit = field.sample((points[a[wall]] + points[b[wall]]) * 0.5)
                good[wall] &= length[wall] <= limit * (1 + 1e-12)
        p, q, r, s = points[u], points[v], points[a], points[b]
        normal = np.cross(q - p, r - p)
        scale = np.linalg.norm(normal, axis=1)
        normal /= scale[:, None]
        # Reject non-planar pairs and non-convex replacement triangles.
        good &= np.abs(np.einsum("ij,ij->i", normal, s - p)) <= 1e-12 * length

        def score(x, y, z):
            area = np.einsum("ij,ij->i", normal, np.cross(y - x, z - x))
            return area / np.sum((y - x) ** 2 + (z - y) ** 2 + (x - z) ** 2, axis=1)

        old = np.minimum(score(p, q, r), score(q, p, s))
        new = np.minimum(score(r, p, s), score(r, s, q))
        valid = np.flatnonzero(good & (new > old + 1e-12) & (old > 0))
        if not len(valid):
            break
        touched = set()
        for k in valid[np.argsort((old - new)[valid], kind="stable")]:
            edge = (min(a[k], b[k]), max(a[k], b[k]))
            if i[k] in touched or j[k] in touched or edge in adjacent:
                continue
            result[i[k]] = (a[k], u[k], b[k])
            result[j[k]] = (a[k], b[k], v[k])
            adjacent[edge] = []
            touched.update((i[k], j[k]))
            flips += 1
    if report is not None:
        report["coplanar_flips"] = dict(
            accepted=flips,
            before=_triangle_scores(points, faces),
            after=_triangle_scores(points, result),
        )
    return result


def refine(points, faces, tags, cfg, *, report=None):
    """Split marked edges consistently on both incident triangles, no projection."""
    controls = settings(cfg)
    _, _, _, grad, cap = controls
    faces = np.asarray(faces, dtype=np.int64)
    tags = np.asarray(tags)
    if len(faces) > cap:
        raise ValueError("surface sizing face budget exceeded")
    source = (np.asarray(points, float), faces, tags)
    h, field, baseline = _initial(points, faces, tags, cfg, controls, report)
    flip_passes = cfg.get("flip_passes", 0)
    xyz = list(np.asarray(points, float))
    size = list(h)
    for _ in range(32):
        samples = _wall_midpoints(xyz, faces, tags, field) if field is not None else {}
        mids = {}
        children = []
        labels = []
        for tri, tag in zip(faces.tolist(), tags):
            a, b, c = tri
            local = [tuple(tri)]
            edges = [(a, b), (b, c), (c, a)]
            # A common deterministic longest-first edge order on this face.
            edges.sort(key=lambda e: (-np.linalg.norm(xyz[e[0]] - xyz[e[1]]), tuple(sorted(e))))
            for u, v in edges:
                edge = tuple(sorted((u, v)))
                target = samples.get(edge, np.inf)
                if np.linalg.norm(xyz[u] - xyz[v]) <= min(size[u], size[v], target) * (1 + 1e-12):
                    continue
                if edge not in mids:
                    mids[edge] = len(xyz)
                    xyz.append((xyz[u] + xyz[v]) * 0.5)
                    size.append(min((size[u] + size[v]) * 0.5, target))
                    if baseline is not None:
                        baseline.append(min((baseline[u] + baseline[v]) * 0.5, target))
                mid = mids[edge]
                for i, face in enumerate(local):
                    if u in face and v in face:
                        # Preserve the current cyclic orientation, not the
                        # orientation of the original edge after another split.
                        k = next(k for k in range(3) if {face[k], face[(k + 1) % 3]} == {u, v})
                        x, y, z = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
                        local[i] = (x, mid, z)
                        local.append((mid, y, z))
                        break
            children.extend(local)
            labels.extend([tag] * len(local))
            if len(children) > cap:
                raise ValueError("surface sizing face budget exceeded")
        if not mids:
            if flip_passes:
                before = faces
                faces = _flip(
                    np.asarray(xyz),
                    faces,
                    tags,
                    np.asarray(size),
                    flip_passes,
                    grad,
                    field,
                    report,
                )
                flip_passes = 0
                if baseline is not None and not np.array_equal(before, faces):
                    # Flips change the projection footprints even on a fixed plane.
                    size = _resample(xyz, faces, tags, baseline, cfg, controls, report)
                    continue
            if "remesh" in cfg:
                from .surface_remesh import remesh

                return remesh(
                    np.asarray(xyz), faces, tags, np.asarray(size), cfg, source, field, report
                )
            return np.asarray(xyz), faces, tags, np.asarray(size)
        faces = np.asarray(children, dtype=np.int64)
        tags = np.asarray(labels)
        if field is not None or "proximity" in cfg:
            size = _resample(
                xyz, faces, tags, baseline if baseline is not None else size, cfg, controls, report
            )
    raise ValueError("surface sizing refinement did not converge")


def _resample(xyz, faces, tags, base, cfg, controls, report):
    size = np.asarray(base, dtype=float)
    if "proximity" in cfg:
        _proximity(xyz, faces, tags, size, cfg["proximity"], controls[0], report)
    # Each oriented manifold edge occurs once in each direction.
    edges = (
        (i, j, np.linalg.norm(xyz[i] - xyz[j]))
        for a, b, c in faces.tolist()
        for i, j in ((a, b), (b, c), (c, a))
        if i < j
    )
    _grade(size, edges, controls[3])
    return size.tolist()
