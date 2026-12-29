"""Cartesian seed-region wrapping with explicit leaks, reject probes and port trims."""

import math

import numpy as np

from . import surface_distance
from .collision import check_intersections
from .schema import WALL, keys, number, vector
from .surface_prep import _cap, _openings, _orient, _read, _valid_tag
from .surface_remesh import Reference, _geom, _volume


def settings(cfg):
    keys(
        cfg,
        ("spacing", "max_gap", "max_deviation", "seed"),
        (
            "seal_openings",
            "channels",
            "outside",
            "max_voxels",
            "projection",
            "max_port_area_change",
            "distance_bound",
        ),
    )
    out = dict(
        seal_openings=[],
        channels=[],
        outside=[],
        max_voxels=3000000,
        projection=0.8,
        max_port_area_change=0.15,
    )
    out.update(cfg)
    out["distance_bound"] = surface_distance.settings(cfg.get("distance_bound", {}))
    vector(out["seed"], "wrapper seed")
    for k in ("spacing", "max_gap", "max_deviation", "projection", "max_port_area_change"):
        out[k] = number(out[k], k, positive=k not in ("max_gap", "projection"))
    if (
        out["max_gap"] < 0
        or not 0 <= out["projection"] <= 1
        or out["max_port_area_change"] >= 1
        or type(out["max_voxels"]) is not int
        or not 512 <= out["max_voxels"] <= 16000000
    ):
        raise ValueError("invalid wrapper controls")
    for k in ("seal_openings", "channels", "outside"):
        if not isinstance(out[k], list) or len(out[k]) > 2048:
            raise ValueError("invalid wrapper probes or openings")
    if any(type(i) is not int or i < 1 for i in out["seal_openings"]):
        raise ValueError("invalid seal_openings")
    for point in out["outside"]:
        vector(point, "outside")
    for channel in out["channels"]:
        keys(channel, ("points", "radius"))
        number(channel["radius"], "channel radius")
        if not isinstance(channel["points"], list) or not 2 <= len(channel["points"]) <= 4096:
            raise ValueError("expected a polyline for each protected channel")
        for point in channel["points"]:
            vector(point, "channel point")
    return out


def _source(path, g, cfg):
    p, f, t = _read(path, g.get("face_data"), g.get("face_map"))
    openings = _openings(p, _orient(f, len(p)))
    seals = cfg["seal_openings"]
    ports = g.get("ports", [])
    if not isinstance(ports, list):
        raise ValueError("ports must be a list")
    tags = {}
    for port in ports:
        keys(port, ("id", "tag"))
        i, tag = port["id"], port["tag"]
        if (
            type(i) is not int
            or i in tags
            or type(tag) is not int
            or tag == WALL
            or not _valid_tag(tag)
            or tag in tags.values()
        ):
            raise ValueError("invalid or duplicate wrapper port")
        tags[i] = tag
    if len(tags) + len(seals) != len(openings) or set(tags) | set(seals) != set(
        range(1, len(openings) + 1)
    ):
        raise ValueError("assign each opening as a physical port or explicit leak")
    # The orientation test uses temporary fans for missing pieces only.
    closed = [f]
    for info, loop, uv in openings:
        closed.append(np.array([[loop[0], a, b] for a, b in zip(loop[1:-1], loop[2:])]))
    if _volume(p, np.vstack(closed)) < 0:
        f = f[:, ::-1].copy()
        openings = _openings(p, _orient(f, len(p)))
    for info, loop, uv in openings:
        if info["id"] in seals:
            # A conservative diameter test makes the fill permission explicit.
            if np.linalg.norm(np.ptp(p[loop], axis=0)) > cfg["max_gap"]:
                raise ValueError("declared leak exceeds wrapper.max_gap")
            continue
        if not info["planar"]:
            raise ValueError("wrapper requires planar physical ports")
        tag = tags[info["id"]]
        if tag in t:
            raise ValueError("duplicate wrapper port tag")
        cap = _cap(loop, uv)
        f = np.vstack((f, cap))
        t = np.r_[t, np.full(len(cap), tag)]
    return p, f, t


def _extend(p, f, t, h):
    """Extend each cap on a straight collar so its original plane can be recovered."""
    from .port_sizing import _rim

    ports = []
    wall = f[t == WALL]
    wall_nodes = np.zeros(len(p), dtype=bool)
    wall_nodes[wall] = True
    parts = [wall]
    all_points = [p]
    offset = len(p)
    for tag in np.unique(t[t != WALL]):
        cap = f[t == tag]
        rim, nodes = _rim(cap, wall_nodes)
        xyz = p[rim]
        origin = xyz.mean(axis=0)
        a, b, c = p[cap.T]
        normal = np.cross(b - a, c - a).sum(axis=0)
        area = np.linalg.norm(normal) / 2
        if area <= 0 or len(rim) > 8192:
            raise ValueError("invalid wrapper port")
        normal /= 2 * area
        if np.max(np.abs((p[nodes] - origin) @ normal)) > 1.0e-5 * np.linalg.norm(
            np.ptp(xyz, axis=0)
        ):
            raise ValueError("nonplanar wrapper port")
        lift = offset + np.arange(len(nodes))
        upper = lift[np.searchsorted(nodes, rim)]
        all_points.append(p[nodes] + h * normal)
        offset += len(nodes)
        parts.extend(
            (
                lift[np.searchsorted(nodes, cap)],
                np.column_stack((rim, np.roll(rim, -1), upper)),
                np.column_stack((np.roll(rim, -1), np.roll(upper, -1), upper)),
            )
        )
        ports.append((int(tag), origin, normal, area))
    if not ports:
        raise ValueError("wrapper needs explicit physical ports")
    return np.vstack(all_points), np.vstack(parts), ports


def _samples(channel, h):
    p = np.asarray(channel["points"], dtype=float)
    radius = channel["radius"]
    length = np.linalg.norm(np.diff(p, axis=0), axis=1)
    steps = np.ceil(length / min(h / 2, radius / 2))
    if np.any(steps < 1) or not steps.sum() <= 65536:
        raise ValueError("invalid or excessive channel samples")
    samples = np.vstack(
        [np.linspace(a, b, int(n), endpoint=False) for a, b, n in zip(p, p[1:], steps)] + [p[-1]]
    )
    return samples, float(np.max(length / steps))


def _region(points, faces, cfg, band):
    """Block samples within the seal band and flood only the specified component."""
    from scipy.ndimage import binary_propagation, distance_transform_edt, gaussian_filter
    from skimage.measure import marching_cubes

    h = cfg["spacing"]
    origin = points.min(axis=0) - band - 4 * h
    extent = (points.max(axis=0) - origin + band + 4 * h) / h
    if not np.isfinite(extent).all() or extent.max() > cfg["max_voxels"]:
        raise ValueError("wrapper voxel budget exceeded")
    dims = tuple(int(v) + 1 for v in np.ceil(extent))
    size = math.prod(dims)
    if size > cfg["max_voxels"]:
        raise ValueError("wrapper voxel budget exceeded")
    ref = Reference(points, faces)
    valid = np.empty(size, dtype=bool)
    for i in range(0, size, 32768):
        j = np.arange(i, min(i + 32768, size))
        x = origin + h * np.stack(np.unravel_index(j, dims), axis=1)
        valid[j] = ref.query(x)[0] > band
    valid = valid.reshape(dims)

    def grid(x):
        index = np.rint((np.asarray(x) - origin) / h)
        if np.any(index < 0) or np.any(index >= dims):
            raise ValueError("wrapper seed or channel lies outside grid")
        return tuple(index.astype(int).T)

    seed = grid(cfg["seed"])
    if not valid[seed]:
        raise ValueError("wrapper seed too close to wall")
    protected = []
    for channel in cfg["channels"]:
        x, step = _samples(channel, h)
        if ref.query(x)[0].min() < channel["radius"] + step / 2:
            raise ValueError("channel clearance is not supported by the input surface")
        # The declared centerline reopens only cells clear of the original
        # wall, even when the sealing band spans the entire local passage.
        path = grid(x)
        protected.append(path)
        ids = np.stack(path, axis=1)
        neighbors = ids[:, None, :] + np.array(
            [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
        )
        ids = np.unique(neighbors.reshape(-1, 3), axis=0)
        inside = ((ids >= 0) & (ids < dims)).all(axis=1)
        ids = ids[inside]
        ids = ids[ref.query(origin + h * ids)[0] > 0.51 * h]
        valid[tuple(ids.T)] = True
    mask = np.zeros(dims, dtype=bool)
    mask[seed] = True
    mask = binary_propagation(mask, mask=valid)
    if any(np.take(mask, [0, -1], axis=k).any() for k in range(3)):
        raise ValueError("wrapper leaked to exterior")
    if any(not mask[path].all() for path in protected):
        raise ValueError("wrapper cannot preserve channel connectivity")
    # Restore the distance lost to the barrier. Use the same length scale
    # everywhere for the default closing, and recheck channels after projection.
    phi = distance_transform_edt(~mask).astype(np.float32)
    phi = gaussian_filter(phi, 0.65)
    v, tri, _, _ = marching_cubes(phi, level=band / h + 0.5, allow_degenerate=False)
    p = origin + v.astype(float) * h
    f = tri.astype(np.int64)
    if _orient(f, len(p)):
        raise ValueError("open wrapped surface")
    if _volume(p, f) < 0:
        f = f[:, ::-1].copy()
    return p, f, dict(shape=list(dims), inside_voxels=int(mask.sum()), voxel_count=size)


def _trim(p, f, t, port, h, tolerance):
    """Clip the connected outboard component at the original port plane."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    tag, origin, n, area = port
    d = (p - origin) @ n
    near = np.abs(d) < 0.08 * h
    d[near] = 0
    edges = np.column_stack((f.ravel(), f[:, [1, 2, 0]].ravel()))
    u, v = edges[(d[edges] > 0).all(axis=1)].T
    graph = coo_matrix((np.ones(len(u)), (u, v)), shape=(len(p), len(p)))
    _, component = connected_components(graph, directed=False)
    positive = np.flatnonzero(d > 0)
    if not len(positive):
        raise ValueError("wrapper did not reach port")
    start = positive[np.linalg.norm(p[positive] - origin, axis=1).argmin()]
    remove = component == component[start]
    hit = remove[f].any(axis=1)
    if np.any(t[hit] != WALL):
        raise ValueError("intersecting wrapper trims")
    crossing = np.flatnonzero(hit & ~remove[f].all(axis=1))
    if not len(crossing):
        raise ValueError("empty wrapper port cut")
    on_plane = np.unique(f[crossing])
    on_plane = on_plane[near[on_plane]]
    p[on_plane] -= ((p[on_plane] - origin) @ n)[:, None] * n
    extra = []
    clipped = []
    mapping = {}
    for row in f[crossing].tolist():
        loop = []
        for a, b in zip(row, row[1:] + row[:1]):
            if not remove[a]:
                loop.append(a)
            if remove[a] != remove[b] and d[a] * d[b] < 0:
                key = tuple(sorted((a, b)))
                if key not in mapping:
                    mapping[key] = len(p) + len(extra)
                    extra.append(p[a] + (p[b] - p[a]) * (d[a] / (d[a] - d[b])))
                loop.append(mapping[key])
        for i in range(1, len(loop) - 1):
            clipped.append([loop[0], loop[i], loop[i + 1]])
    xyz = np.vstack((p, np.array(extra).reshape(-1, 3)))
    nodes, inv = np.unique(
        np.vstack((f[~hit], np.array(clipped, dtype=int).reshape(-1, 3))), return_inverse=True
    )
    p = xyz[nodes]
    f = inv.reshape(-1, 3)
    t = np.r_[t[~hit], np.full(len(clipped), WALL)]
    loops = _openings(p, _orient(f, len(p)))
    if len(loops) != 1 or not loops[0][0]["planar"]:
        raise ValueError("wrapper trim requires one simple planar loop per port")
    info, rim, uv = loops[0]
    change = abs(info["area"] / area - 1)
    if change > tolerance or len(rim) > 8192:
        raise ValueError("wrapper port area drift or rim budget exceeded")
    cap = _cap(rim, uv)
    return (
        p,
        np.vstack((f, cap)),
        np.r_[t, np.full(len(cap), tag)],
        dict(
            tag=tag,
            area_before=float(area),
            area_after=info["area"],
            relative_change=float(change),
            rim_vertices=len(rim),
        ),
    )


def _probes(p, f, cfg):
    import igl

    points = np.ascontiguousarray(p, dtype=float)
    faces = np.ascontiguousarray(f, dtype=np.int64)
    probes = np.array([cfg["seed"], *cfg["outside"]], dtype=float)
    winding = igl.winding_number(points, faces, probes)
    if (
        not np.isfinite(winding).all()
        or abs(winding[0] - 1) > 1.0e-5
        or np.any(np.abs(winding[1:]) > 1.0e-5)
    ):
        raise ValueError("wrapper seed or exterior probe failed")
    checked = []
    ref = Reference(points, faces)
    for channel in cfg["channels"]:
        x, step = _samples(channel, cfg["spacing"])
        # Distance to a closed set is 1-Lipschitz. This accounts for every
        # point between consecutive samples, including polyline turns.
        radius = ref.query(x)[0].min() - step / 2
        if (
            radius < channel["radius"]
            or abs(igl.winding_number(points, faces, x[:1])[0] - 1) > 1.0e-5
        ):
            raise ValueError("wrapper reduced protected channel clearance")
        checked.append(
            dict(min_radius_bound=float(radius), samples=len(x), required_radius=channel["radius"])
        )
    return checked


def wrap(path, g):
    cfg = settings(g["wrapper"])
    h = cfg["spacing"]
    band = max(0.875 * h, cfg["max_gap"] / 2)
    original, source, tags = _source(path, g, cfg)
    wall = source[tags == WALL]
    ref = Reference(original, wall)
    extended, faces, ports = _extend(original, source, tags, band + 3 * h)
    p, f, report = _region(extended, faces, cfg, band)
    t = np.full(len(f), WALL)
    records = []
    for port in ports:
        p, f, t, trim = _trim(p, f, t, port, h, cfg["max_port_area_change"])
        records.append(trim)
    if _orient(f, len(p)) or _volume(p, f) <= 0:
        raise ValueError("invalid trimmed wrapper orientation")
    # Keep all cap vertices on their planes. Backtrack on triangle reversal,
    # self contact or loss of required path clearance.
    movable = np.ones(len(p), dtype=bool)
    movable[f[t != WALL]] = False
    delta = np.zeros_like(p)
    delta[movable] = ref.query(p[movable])[2] - p[movable]
    # On the rim only permit the in-plane part of a wall projection.
    rim_mask = np.zeros(len(p), dtype=bool)
    rim_mask[f[t == WALL]] = True
    for tag, _, axis, _ in ports:
        rim = np.unique(f[t == tag])
        rim = rim[rim_mask[rim]]
        shift = ref.query(p[rim])[2] - p[rim]
        delta[rim] = shift - (shift @ axis)[:, None] * axis
    normal, _ = _geom(p[f])
    failure = "invalid wrapper"
    for relax in dict.fromkeys([cfg["projection"] * a for a in (1.0, 0.75, 0.5, 0.25, 0.0)]):
        q = p + relax * delta
        n, quality = _geom(q[f])
        if np.any(np.sum(n * normal, axis=1) <= 0.1) or quality.min() < 1.0e-8:
            failure = "degenerate projected wrap"
            continue
        try:
            for tag, _, axis, area in ports:
                a, b, c = q[f[t == tag].T]
                value = float((np.cross(b - a, c - a) @ axis).sum() / 2)
                change = float(abs(value / area - 1))
                if change > cfg["max_port_area_change"]:
                    raise ValueError("projected wrapper port area drift")
                next(x for x in records if x["tag"] == tag).update(
                    area_after=value, relative_change=change
                )
            check_intersections(q, f, context="projected wrapper")
            paths = _probes(q, f, cfg)
            candidate = Reference(q, f[t == WALL])
            to_input = surface_distance.directed(
                candidate, ref, cfg["max_deviation"], cfg["distance_bound"]
            )
            from_input = surface_distance.directed(
                ref, candidate, cfg["max_deviation"], cfg["distance_bound"]
            )
        except ValueError as exc:
            failure = str(exc)
            continue
        report.update(
            ports=records,
            projection_fraction=relax,
            protected_channels=paths,
            to_input=to_input,
            from_input=from_input,
            seal_openings=cfg["seal_openings"],
            source_triangles=len(source),
            wrapped_triangles=len(f),
            band=band,
        )
        return (q, f, t), report
    raise ValueError(failure)
