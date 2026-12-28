"""Advance tagged triangular walls with discrete layer stops and concave creases.

Every layer face has the same three *column* IDs until a column stops.
One stopped corner yields a pyramid, two a tetrahedron. At a re-entrant
edge separate the two normals without duplicating any wall vertices.
The gap is filled by coning its sides, keeping both prism quads intact.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .collision import TriangleContactError, check_intersections
from .domains import label_faces
from .layer_branch import _directions
from .layer_feedback_bundle import _oriented, _source
from .layer_thickness import wall_targets
from .port_sizing import move_interiors
from .pyramid_quality import pyramid5_metrics
from .quality import analyze
from .schema import FLUID, WALL, keys, number, vector
from .surface import _boundary, normals, validate_core
from .surface_layers import port_geometry
from .wedge_quality import _wedge_status

FIELDS = {"adaptive_points", "adaptive_faces", "adaptive_tags", "adaptive_nodes"}


def settings(policy):
    if {"branch_repair", "feedback_guard", "clearance_guard"} & policy.keys():
        raise ValueError("adaptive_front replaces fixed-count layer guards")
    cfg = policy["adaptive_front"]
    keys(
        cfg,
        (),
        (
            "min_layers",
            "max_retries",
            "split_above_deg",
            "tip_angle_deg",
            "balance_above_deg",
            "local_limits",
            "min_full_coverage",
            "counts",
            "redistribute",
        ),
    )
    n = policy["layers"]
    floor, retries = cfg.get("min_layers", 1), cfg.get("max_retries", 16)
    angle = number(cfg.get("split_above_deg", 180), "split_above_deg")
    balance = number(cfg.get("balance_above_deg", 30), "balance_above_deg", positive=False)
    coverage = number(cfg.get("min_full_coverage", 0), "min_full_coverage", positive=False)
    if (
        type(n) is not int
        or not 1 <= n <= 1000
        or type(floor) is not int
        or not 1 <= floor <= n
        or type(retries) is not int
        or not 0 <= retries <= 128
        or not 0 <= coverage <= 1
        or angle > 180
        or not 0 <= balance <= 90
    ):
        raise ValueError("invalid adaptive_front controls")
    if type(cfg.get("redistribute", False)) is not bool:
        raise ValueError("redistribute must be boolean")
    tip = {}
    if "tip_angle_deg" in cfg:
        limit = number(cfg["tip_angle_deg"], "tip_angle_deg")
        if not limit < 90 or angle == 180:
            raise ValueError("tip_angle_deg requires a crease split and an angle below 90")
        tip["tip_angle_deg"] = limit
    if "counts" in cfg:
        counts = cfg["counts"]
        if (
            not isinstance(counts, list)
            or not 1 <= len(counts) <= 200000
            or any(type(i) is not int or not floor <= i <= n for i in counts)
        ):
            raise ValueError("expected one valid design count per wall vertex")
    limits = cfg.get("local_limits", [])
    if not isinstance(limits, list) or len(limits) > 1024:
        raise ValueError("invalid adaptive_front local_limits")
    for entry in limits:
        keys(entry, ("center", "radius", "layers"))
        vector(entry["center"], "center")
        number(entry["radius"], "radius")
        if type(entry["layers"]) is not int or not floor <= entry["layers"] <= n:
            raise ValueError("invalid adaptive_front local layer count")
    return dict(
        min_layers=floor,
        max_retries=retries,
        split_above_deg=angle,
        balance_above_deg=balance,
        local_limits=limits,
        min_full_coverage=coverage,
        redistribute=cfg.get("redistribute", False),
        **tip,
    )


@dataclass
class Front:
    xyz: np.ndarray
    cells: np.ndarray
    wedges: np.ndarray
    pyramids: np.ndarray
    heights: np.ndarray
    first: np.ndarray
    rings: np.ndarray
    columns: np.ndarray
    front: np.ndarray
    markers: np.ndarray
    boundary: dict
    report: dict

    def plc(self):
        nodes, inverse = np.unique(self.front, return_inverse=True)
        return nodes, (self.xyz[nodes], inverse.reshape(-1, 3), self.markers)


class _Retry(ValueError):
    def __init__(self, reason, vertices):
        self.vertices = np.unique(vertices)
        super().__init__(reason)


def _fans(points, wall, nodes, planes, cfg, smoothing, thickness):
    """Split internal degree-two ridge vertices into the two incident patches.

    Endpoints share one column unless a valid three-sector tip is found.
    Reject non-simple creases and avoid detaching columns at the port rims.
    """
    root = nodes.tolist()
    col = np.searchsorted(nodes, wall)
    ridges = []
    junctions = []
    overrides = []
    far = {}
    if cfg["split_above_deg"] < 180:
        sides = {}
        n = normals(points, wall)
        n /= np.linalg.norm(n, axis=1)[:, None]
        for i, (a, b, c) in enumerate(wall.tolist()):
            for u, v in ((a, b), (b, c), (c, a)):
                if (u, v) in sides:
                    raise ValueError("inconsistent wall edge winding")
                sides[u, v] = i
        cutoff = np.cos(np.deg2rad(cfg["split_above_deg"]))
        incident = defaultdict(list)
        for (u, v), i in sides.items():
            if u >= v or (v, u) not in sides:
                continue
            j = sides[v, u]
            if n[i] @ n[j] < cutoff and np.cross(n[i], n[j]) @ (points[v] - points[u]) < 0:
                ridges.append((i, j, u, v))
                incident[u].append(v)
                incident[v].append(u)
        rim = {int(v) for r, _ in planes for v in r}
        corners = defaultdict(dict)
        for i, face in enumerate(wall.tolist()):
            for k, u in enumerate(face):
                if u in incident:
                    corners[u][i] = k
        if "tip_angle_deg" in cfg:
            from .front_tip import sectors

            targets = np.zeros(len(points))
            targets[nodes] = thickness
            tips = sectors(
                points, wall, n, sides, incident, corners, rim, cfg["tip_angle_deg"], targets
            )
            for u, (faces, groups, dirs, extra) in tips.items():
                columns = [int(np.searchsorted(nodes, u)), len(root), len(root) + 1]
                junctions.append(columns)
                overrides.append(dirs[:3])
                far.update(zip(np.searchsorted(nodes, extra), dirs[3:], strict=True))
                root.extend([u, u])
                for i, g in zip(faces, groups, strict=True):
                    col[i, corners[u][i]] = columns[g]
                for v in extra:
                    i, j = sides[u, v], sides[v, u]
                    ridges.append((i, j, u, v))
                    for k in (i, j):
                        corners[v][k] = wall[k].tolist().index(v)
        for u, ends in incident.items():
            if len(ends) == 1:
                continue
            if len(ends) != 2 or u in rim:
                raise ValueError("adaptive_front needs non-branching creases away from port rims")
            # Walk the face fan without crossing either crease edge.
            stack = [sides[u, ends[0]]]
            visited = set()
            while stack:
                i = stack.pop()
                if i in visited:
                    continue
                visited.add(i)
                for v in wall[i]:
                    if v != u and v not in ends:
                        if (v, u) not in sides or (u, v) not in sides:
                            raise ValueError("open ridge fan")
                        stack.extend([sides[v, u], sides[u, v]])
            if len(visited) == len(corners[u]):
                raise ValueError("cannot split incident ridge patches")
            for i in visited:
                col[i, corners[u][i]] = len(root)
            root.append(u)
    root = np.asarray(root, dtype=int)
    gaps = []
    for i, j, u, v in ridges:
        a, b = (int(col[i, corners[x][i]]) for x in (u, v))
        c, d = (int(col[j, corners[x][j]]) for x in (u, v))
        if a != c or b != d:
            gaps.append((a, b, c, d))
    ids = np.arange(len(root))
    projected = [(np.searchsorted(nodes, rim), n) for rim, n in planes]
    direction, _, cosine = _directions(
        points[root], col, ids, projected, smoothing, 1e-4, cfg["balance_above_deg"]
    )
    if junctions:
        direction[np.asarray(junctions)] = np.asarray(overrides)
        for idx, vec in far.items():
            direction[idx] = vec
        cosine = float(-np.einsum("ijk,ik->ij", direction[col], n).max())
    return root, col, gaps, direction, cosine, junctions


def _reduce(h, edges, gaps):
    """Greatest allowed integer count with adjacent differences at most one."""
    a, b = edges.T
    while True:
        prev = h.copy()
        if len(gaps):
            u, v = gaps.T
            np.minimum.at(h, u, prev[v])
            np.minimum.at(h, v, prev[u])
        np.minimum.at(h, a, prev[b] + 1)
        np.minimum.at(h, b, prev[a] + 1)
        if np.array_equal(prev, h):
            return


def _cycle(ids):
    # Remove only collapsed polygon edges, in cyclic order.
    return list(dict.fromkeys(map(int, ids)))


def _tri(ids):
    q = _cycle(ids)
    if len(q) == 4:
        i = q.index(min(q))
        q = q[i:] + q[:i]
        return [q[:3], [q[0], q[2], q[3]]]
    return [q] if len(q) == 3 else []


def _base(inner, outer, u, v, root):
    # The diagonal always runs from the inner node of the smaller
    # source ID to the outer node of the larger, including on stopped sides.
    q = [inner[u], inner[v], outer[v], outer[u]]
    if root[u] > root[v]:
        q = q[1:] + q[:1]
    return _cycle(q)


def _diagonal(q):
    return [q[:3], [q[0], q[2], q[3]]] if len(q) == 4 else [q] if len(q) == 3 else []


def _gap_center(xyz, quads, tris, source):
    """Find an interior point visible from *both* diagonals of each quad."""
    planes = list(tris)
    for q in quads:
        planes.extend([(q[i], q[(i + 1) % 4], q[(i + 2) % 4]) for i in range(4)])
    ids = np.array(planes)
    x = xyz[np.unique(ids)]
    mid = x.mean(axis=0)
    size = np.max(np.ptp(x, axis=0))
    a, b, c = ((xyz[ids] - mid) / size).transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    if np.any(length < 1.0e-13):
        raise _Retry("degenerate crease transition", source)
    n /= length[:, None]
    offset = np.einsum("ij,ij->i", a, n)
    if offset.max() < -1.0e-8:
        return mid
    from scipy.optimize import linprog

    # Inscribed ball of the triangulated cell kernel.
    res = linprog(
        [0.0, 0.0, 0.0, -1.0],
        A_ub=np.column_stack((-n, np.ones(len(n)))),
        b_ub=-offset,
        bounds=[(-1.0, 1.0)] * 3 + [(0.0, 1.0)],
        method="highs",
    )
    if not res.success or res.x[3] < 1.0e-8:
        raise _Retry("no positive crease transition", source)
    return mid + size * res.x[:3]


def _corner_fill(xyz, tri):
    """Cone a small triangular cavity from its best visible existing corner."""
    from .quality import _metrics

    best = None
    score = 0.0
    for u in np.unique(tri).tolist():
        cells = [f + [u] for f in tri if u not in f]
        try:
            q = _metrics(xyz, np.asarray(cells))[1]
        except ValueError:
            continue
        if q.min() > score:
            best = cells
            score = q.min()
    return best


def _transition(xyz, rings, root, gaps, heights, pyramids, tets, shell, wedges, source, junctions):
    centers = []
    cuts = {}
    for a, b, c, d in gaps:
        depth = heights[root[a]]
        for k in range(1, depth + 1):
            outer, inner = rings[k - 1 : k + 1]
            # The loop orientations point into the gap (out of each
            # neighboring prism), so the center is a positive apex.
            quads = [_base(inner, outer, u, v, root) for u, v in ((a, b), (d, c))]
            bottom = _tri([outer[a], outer[b], outer[d], outer[c]])
            top = _tri([inner[b], inner[a], inner[c], inner[d]])
            ends = _tri([inner[a], outer[a], outer[c], inner[c]]) + _tri(
                [outer[b], inner[b], inner[d], outer[d]]
            )
            tri = bottom + top + ends
            if (k == 1 or junctions) and (a == c or b == d):
                # At a taper the two sides share two edges. Their bilinear
                # corner planes coincide, so no pair of pyramids with a
                # common apex can have strictly positive corner determinants.
                # Triangulate *both* sides through the separated inner tips.
                common = set(quads[0]) & set(quads[1])
                for q in quads:
                    if q[0] in common and q[2] in common:
                        q = q[1:] + q[:1]
                    cuts[tuple(sorted(q))] = _diagonal(q)
                    tri.extend(_diagonal(q))
                quads = []
                if junctions:
                    cells = _corner_fill(xyz, tri)
                    if cells is not None:
                        tets.extend(cells)
                        shell.extend(top)
                        continue
            center = _gap_center(xyz, quads, tri, root[[a, b]])
            idx = len(xyz) + len(centers)
            centers.append(center)
            pyramids.extend([q + [idx] for q in quads])
            tets.extend([f + [idx] for f in tri])
            shell.extend(top)
    for cols in junctions:
        u = int(root[cols[0]])
        for k in range(1, heights[u] + 1):
            outer, inner = rings[k - 1 : k + 1, cols]
            top = inner.tolist()
            shell.append(top)
            if k == 1:
                tets.append([*top, u])
                continue
            faces = [top, outer[::-1].tolist()]
            for i in range(3):
                faces.extend(_tri([inner[i], inner[i - 1], outer[i - 1], outer[i]]))
            cells = _corner_fill(xyz, faces)
            if cells is not None:
                tets.extend(cells)
                continue
            idx = len(xyz) + len(centers)
            centers.append(_gap_center(xyz, [], faces, [u]))
            tets.extend([side + [idx] for side in faces])
    if cuts:
        # Cone only the adjacent prisms. Other prism sides remain intact.
        keep = np.ones(len(wedges), dtype=bool)
        candidates = np.flatnonzero(np.any(np.isin(wedges[:, :3], np.array(list(cuts))), axis=1))
        for i in candidates:
            w = wedges[i].tolist()
            sides = [_base(w[:3], w[3:], k, (k + 1) % 3, source[w[:3]]) for k in range(3)]
            if not any(tuple(sorted(q)) in cuts for q in sides):
                continue
            tri = [w[:3], w[3:][::-1]]
            quads = []
            for q in sides:
                key = tuple(sorted(q))
                if key in cuts:
                    tri.extend([t[::-1] for t in cuts.pop(key)])
                else:
                    quads.append([q[0], q[3], q[2], q[1]])
            idx = len(xyz) + len(centers)
            centers.append(_gap_center(xyz, quads, tri, source[w[:3]]))
            pyramids.extend([q + [idx] for q in quads])
            tets.extend([f + [idx] for f in tri])
            keep[i] = False
        if cuts:
            raise ValueError("incomplete crease taper")
        wedges = wedges[keep]
    return (np.vstack((xyz, centers)) if centers else xyz), wedges


def _split(wedges, pyramids, tets):
    # All active inner nodes are created in source order within a ring.
    perm = np.argsort(wedges[:, :3], axis=1)
    a, b, c = np.take_along_axis(wedges[:, :3], perm, axis=1).T
    u, v, w = np.take_along_axis(wedges[:, 3:], perm, axis=1).T
    split = np.column_stack((a, b, c, w, a, v, b, w, a, u, v, w)).reshape(-1, 3, 4)
    i, j, k = perm.T
    rev = (i > j) ^ (j > k) ^ (i > k)
    split[rev] = split[rev][:, :, [1, 0, 2, 3]]
    py = pyramids[:, [0, 1, 2, 4, 0, 2, 3, 4]].reshape(-1, 4)
    return np.vstack((split.reshape(-1, 4), py, np.asarray(tets, dtype=int).reshape(-1, 4)))


def _arrange(p, f, t, root, col, gaps, direction, heights, h, steps, edge_tags, junctions):
    nodes = np.unique(root)
    wall = f[t == WALL]
    rings = [root]
    offset = len(p)
    positions = [p.copy()]
    # Sort equal-depth column IDs by source node for diagonal consistency.
    order = np.argsort(root, kind="stable")
    for k, s in enumerate(steps[1:], 1):
        active = order[heights[root[order]] >= k]
        ids = rings[-1].copy()
        ids[active] = offset + np.arange(len(active))
        offset += len(active)
        positions.append(p[root[active]] + (s[active] * h[active])[:, None] * direction[active])
        rings.append(ids)
    rings = np.asarray(rings)
    xyz = np.vstack(positions)
    source = np.concatenate(
        [np.arange(len(p)), *[root[order][heights[root[order]] >= k] for k in range(1, len(steps))]]
    )
    final = np.arange(len(p))
    final[nodes] = rings[-1, : len(nodes)]
    # Move cap interiors but keep the physical wall and its rims fixed.
    original = np.setdiff1d(np.arange(len(p)), nodes)
    if len(original):
        xyz[original] = move_interiors(p, xyz[final], f, t)[original]
    caps = f[t != WALL]
    cap_tags = t[t != WALL]
    front = final[caps]
    boundary = _boundary(front, cap_tags)
    boundary.update(_boundary(wall, np.full(len(wall), WALL)))
    wedges, pyramids, tets = [], [], []
    shell = [wall]
    rims = [
        (*np.searchsorted(nodes, edge), val[0]) for edge, val in edge_tags.items() if len(val) == 1
    ]
    for k in range(1, len(rings)):
        outer, inner = rings[k - 1 : k + 1]
        rising = outer[col] != inner[col]
        count = rising.sum(axis=1)
        ids = col[count == 3]
        wedges.append(np.column_stack((inner[ids], outer[ids])))
        shell.append(inner[col[count > 0]])
        for i in np.flatnonzero(count == 2):
            a, b, c = np.roll(col[i], -int(np.argmin(rising[i])))
            q = _base(inner, outer, c, b, root)
            pyramids.append(q + [outer[a]])
        for i in np.flatnonzero(count == 1):
            a, b, c = np.roll(col[i], -int(np.argmax(rising[i])))
            tets.append([inner[a], inner[b], inner[c], outer[a]])
        for u, v, tag in rims:
            if outer[u] != inner[u] or outer[v] != inner[v]:
                for tri in _diagonal(_base(inner, outer, u, v, root)):
                    boundary[tuple(sorted(tri))] = tag
    wedges = np.vstack(wedges)
    _, _, bad = _wedge_status(xyz, wedges)
    if bad.any():
        raise _Retry("folded prism", source[wedges[bad]])
    bridge = []
    xyz, wedges = _transition(
        xyz, rings, root, gaps, heights, pyramids, tets, bridge, wedges, source, junctions
    )
    # The core owns one triangle per source face plus the last ridge strips.
    top = rings[-1]
    strips = [top[cols].tolist() for cols in junctions]
    for a, b, c, d in gaps:
        strips.extend(_tri([top[b], top[a], top[c], top[d]]))
    front = np.vstack((front, top[col], np.asarray(strips, dtype=int).reshape(-1, 3)))
    markers = np.r_[cap_tags, np.full(len(front) - len(caps), WALL)]
    pyramids = np.asarray(pyramids, dtype=int).reshape(-1, 5)
    if len(pyramids):
        try:
            pyramid5_metrics(xyz, pyramids)
        except ValueError as exc:
            for cell in pyramids:
                try:
                    pyramid5_metrics(xyz, cell[None, :])
                except ValueError:
                    raise _Retry("folded pyramid", source[cell[:4]]) from exc
            raise
    cells = _split(wedges, pyramids, tets)
    a, b, c, d = xyz[cells.T]
    jac = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    if np.any(jac <= 0):
        ids = cells[jac <= 0].ravel()
        raise _Retry("folded layer tetrahedron", source[ids[ids < len(source)]])
    reverse = (
        np.einsum("ij,ij->i", normals(xyz, front[: len(f)]), normals(p, np.vstack((caps, wall))))
        <= 0
    )
    if reverse.any():
        raise _Retry("reversed inward face", source[front[: len(f)][reverse]])
    # Every lifted sheet once, plus all cap bands. No artificial duplicates
    # for columns which stopped before the last global ring.
    skin = np.vstack(
        (*shell[1:], np.asarray(bridge, dtype=int).reshape(-1, 3), np.asarray(list(boundary)))
    )
    try:
        check_intersections(xyz, skin, context="adaptive layer surfaces", stable=True)
    except TriangleContactError as exc:
        raise _Retry("contact", source[skin[list(exc.triangles)]]) from exc
    return Front(
        xyz,
        cells,
        wedges,
        pyramids,
        heights[wall],
        (h * steps[1])[col],
        rings,
        col,
        front,
        markers,
        boundary,
        {},
    )


def advance(points, faces, tags, policy, scale):
    from .surface_layers import settings as layer_settings

    _, steps, smoothing = layer_settings(policy)
    p, f, t = _source(points, faces, tags)
    cfg = settings(policy)
    n = policy["layers"]
    if n * len(f) > 1500000 or (cfg["max_retries"] + 1) * n * len(f) > 25000000:
        raise ValueError("adaptive_front layer budget exceeded")
    check_intersections(p, f, context="adaptive layer source")
    wall = f[t == WALL]
    nodes, thickness, _ = wall_targets(p * scale, wall, policy, scale)
    planes, edge_tags = port_geometry(p, f, t, nodes)
    root, col, gaps, direction, cosine, junctions = _fans(
        p, wall, nodes, planes, cfg, smoothing, thickness
    )
    h = thickness[np.searchsorted(nodes, root)]
    heights = np.full(len(p), n, dtype=int)
    raw = policy["adaptive_front"]
    if "counts" in raw:
        if len(raw["counts"]) != len(nodes):
            raise ValueError("adaptive_front count array differs from wall node count")
        heights[nodes[np.lexsort(p[nodes].T[::-1])]] = raw["counts"]
    for entry in cfg["local_limits"]:
        near = nodes[np.linalg.norm(p[nodes] - entry["center"], axis=1) <= entry["radius"]]
        if not len(near):
            raise ValueError("adaptive_front local limit misses wall")
        heights[near] = np.minimum(heights[near], entry["layers"])
    edges = np.column_stack((wall.ravel(), wall[:, [1, 2, 0]].ravel()))
    crease_edges = root[np.asarray(gaps, dtype=int).reshape(-1, 4)[:, :2]]
    _reduce(heights, edges, crease_edges)
    designed = heights.copy()
    steps = np.broadcast_to(steps[:, None], (n + 1, len(root)))
    if cfg["redistribute"]:
        from .layers import fractions

        steps = steps.copy()
        for k in np.unique(designed[nodes]):
            part = designed[root] == k
            steps[: k + 1, part] = fractions(int(k), policy.get("growth", 1))[:, None]
    events = []
    for attempt in range(cfg["max_retries"] + 1):
        _reduce(heights, edges, crease_edges)
        full = float((heights[wall].min(axis=1) == n).mean())
        if full < cfg["min_full_coverage"]:
            raise ValueError("adaptive_front full-layer coverage below limit")
        try:
            result = _arrange(
                p, f, t, root, col, gaps, direction, heights, h, steps, edge_tags, junctions
            )
            break
        except _Retry as exc:
            ids = np.intersect1d(exc.vertices, nodes)
            ids = ids[heights[ids] > cfg["min_layers"]]
            if not len(ids) or attempt == cfg["max_retries"]:
                raise ValueError(
                    f"adaptive_front cannot resolve {exc} within layer limits"
                ) from exc
            # Drop the deepest offending fronts. Keep all remaining physical
            # heights fixed instead of stretching the first layer to compensate.
            ids = ids[heights[ids] == heights[ids].max()]
            heights[ids] -= 1
            events.append(dict(reason=str(exc), source_nodes=ids.tolist()))
    result.report.update(
        settings=cfg
        if cfg["redistribute"]
        else {k: v for k, v in cfg.items() if k != "redistribute"},
        events=events,
        creases=len(gaps),
        split_wall_nodes=len(root) - len(nodes),
        min_incident_cosine=cosine,
        full_layer_coverage=full,
        reduced_nodes=int(np.sum(heights[nodes] < n)),
        layers_by_vertex={
            str(i): int(np.sum(heights[nodes] == i)) for i in np.unique(heights[nodes])
        },
        transition_pyramids=len(result.pyramids),
        transition_tets=len(result.cells) - 3 * len(result.wedges) - 2 * len(result.pyramids),
    )
    if "tip_angle_deg" in cfg:
        result.report.update(
            split_wall_nodes=len(root) - len(nodes) - len(junctions),
            three_sector_tips=len(junctions),
            tip_vertices=[int(root[cols[0]]) for cols in junctions],
        )
    if cfg["redistribute"]:
        result.report.update(
            contact_or_fold_reduced_nodes=int(np.sum(heights[nodes] < designed[nodes])),
            design_coverage=float(np.all(heights[wall] == designed[wall], axis=1).mean()),
        )
    return result


def assemble(source, layer, fill):
    """Keep original wall IDs and assign new IDs only to free Tet4 core vertices."""
    nodes, plc = layer.plc()
    _, _, mapping = validate_core(*plc, fill)
    xyz, tets = fill[:2]
    global_ids = np.full(len(xyz), -1)
    global_ids[mapping] = nodes
    free = global_ids < 0
    global_ids[free] = len(layer.xyz) + np.arange(free.sum())
    p = np.vstack((layer.xyz, xyz[free]))
    c = np.vstack((layer.cells, global_ids[tets]))
    a = analyze(p, c, np.full(len(c), FLUID))
    labels = label_faces(a, layer.boundary)
    layout = dict(
        wedges=layer.wedges,
        tetra_ids=np.arange(len(layer.wedges) * 3).reshape(-1, 3),
        adaptive_points=source[0],
        adaptive_faces=source[1],
        adaptive_tags=source[2],
        adaptive_nodes=np.arange(len(layer.xyz)),
    )
    return p, c, a.faces, labels, layout


def replay(points, cells, regions, analysis, tags, wedges, groups, policy, scale, evidence):
    """Regenerate only the layer region. No volume mesher or original files needed."""
    if evidence is None or set(evidence) != FIELDS:
        raise ValueError("missing adaptive front evidence")
    layer = advance(
        evidence["adaptive_points"],
        evidence["adaptive_faces"],
        evidence["adaptive_tags"],
        policy,
        scale,
    )
    nodes = evidence["adaptive_nodes"]
    n = len(layer.cells)
    if (
        nodes.dtype.kind not in "iu"
        or not np.array_equal(nodes, np.arange(len(layer.xyz)))
        or not np.array_equal(points[: len(nodes)], layer.xyz * scale)
        or not np.array_equal(cells[:n], layer.cells)
        or np.any(regions[:n] != FLUID)
        or not np.array_equal(wedges, layer.wedges)
        or not np.array_equal(groups, np.arange(len(wedges) * 3).reshape(-1, 3))
    ):
        raise ValueError("adaptive layer replay differs from Tet4 mesh")
    fluid = regions[analysis.owners] == FLUID
    if _boundary(analysis.faces[fluid], tags[fluid]) != layer.boundary:
        raise ValueError("adaptive layer boundary labels differ")
    core = cells[n:][regions[n:] == FLUID]
    ids, inv = np.unique(core, return_inverse=True)
    state = analyze(points[ids], inv.reshape(-1, 4), np.full(len(core), FLUID))
    if _oriented(ids[state.faces]) != _oriented(layer.front):
        raise ValueError("adaptive front does not match Tet4 core")
    return layer
