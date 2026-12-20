"""Coordinated tangential relaxation and diagonal selection for CAD Tet4 columns."""

from dataclasses import dataclass

import numpy as np

from . import cad_patches
from .schema import keys, number
from .spr_metric import scores


def settings(cfg):
    if not cad_patches.enabled(cfg["geometry"]) or any(
        key in cfg for key in ("centerline", "adapt", "meshopt", "repair")
    ):
        raise ValueError("layer_opt requires CAD boundary layers, optionally after spr")
    raw = cfg["layer_opt"]
    profiles, _ = cad_patches.settings(cfg["geometry"])
    defaults = dict(
        passes=2,
        max_columns=1000,
        max_tilt_deg=5.0,
        reconnect=True,
        target=0.2,
        patches=list(range(1, len(profiles) + 1)),
    )
    keys(raw, (), (*defaults, "backend", "sliver_passes", "interface"))
    if raw.get("backend", "python") not in ("python", "native"):
        raise ValueError("layer_opt.backend must be python or native")
    p = {**defaults, **raw}
    for k, limit in (("passes", 10), ("max_columns", 100000)):
        if type(p[k]) is not int or not 1 <= p[k] <= limit:
            raise ValueError(f"invalid layer_opt.{k}")
    tilt = number(p["max_tilt_deg"], "layer_opt.max_tilt_deg", positive=False)
    sliver = p.get("sliver_passes", 0)
    if type(sliver) is not int or not 0 <= sliver <= 8 or (
        sliver and (not tilt or p.get("backend") != "native")
    ):
        raise ValueError("sliver_passes requires native motion and at most eight passes")
    if not 0 <= tilt <= 12 or number(p["target"], "layer_opt.target") > 1:
        raise ValueError("layer_opt requires max_tilt_deg in [0,12] and target in (0,1]")
    if type(p["reconnect"]) is not bool or not (tilt or p["reconnect"]):
        raise ValueError("enable column motion or reconnection")
    ids = p["patches"]
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or not 1 <= i <= len(profiles) for i in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("invalid layer_opt patch selection")
    if "interface" in raw:
        options = raw["interface"]
        defaults = dict(max_slide=0.0, passes=4, weight_limit=0.0, joint=True)
        keys(options, (), tuple(defaults))
        params = {**defaults, **options}
        if p.get("backend") != "native" or not cad_patches.local(cfg["geometry"]):
            raise ValueError("interface requires native layer_opt and labelled CAD patches")
        if (
            type(params["passes"]) is not int
            or not 1 <= params["passes"] <= 8
            or type(params["joint"]) is not bool
        ):
            raise ValueError("invalid interface passes or joint flag")
        limit = number(params["max_slide"], "interface.max_slide", positive=False)
        weight = number(params["weight_limit"], "interface.weight_limit", positive=False)
        if limit < 0 or not 0 <= weight <= 1 or not (params["joint"] or weight or limit):
            raise ValueError("invalid interface displacement, weight or disabled stage")
        if (params["joint"] or weight) and not p["reconnect"]:
            raise ValueError("joint cavities and exudation require reconnect")
        if weight and ("spr" not in cfg or cfg["spr"].get("ratio", 1.5) <= 1):
            raise ValueError("interface exudation requires anisotropic spr")
        p["interface"] = params
    return p


@dataclass
class Columns:
    layout: cad_patches.Plan
    roots: np.ndarray
    station: np.ndarray
    active: np.ndarray
    eligible: np.ndarray
    slot: np.ndarray
    shells: np.ndarray


@dataclass
class _IndexedColumns(Columns):
    """Reference backend only. Native code constructs its own incidence."""

    nodes: dict
    stars: dict
    fans: dict


def _index(items, ids, subset):
    groups = {i: [] for i in subset}
    for row, idx in zip(items.tolist(), ids.tolist()):
        for i in set(row):
            if i in groups:
                groups[i].append(idx)
    return {i: np.array(v, dtype=int) for i, v in groups.items()}


def columns(x, t, layer, a, plan, p):
    """Use the audited selection. No CAD calls or new geodesic search here."""
    wall = a.faces[a.neighbors >= 0]
    n = len(plan.zone)
    active = np.flatnonzero(plan.zone)
    roots = np.full(len(x), -1, dtype=int)
    roots[:n] = np.arange(n)
    shells = []
    station = np.full(len(x), -1, dtype=int)
    station[:n] = 0
    for level, start, end, _, _ in plan.steps(len(x) - plan.intermediate):
        moving = np.flatnonzero(end != start)
        roots[end[moving]] = moving
        station[end[moving]] = level
        shells.append(end[wall[(plan.counts[wall] >= level).any(axis=1)]])
    shells = np.vstack(shells)
    # Pin caps, patch junctions and the entire one-ring of unselected columns.
    blocked = np.zeros(n, bool)
    exterior = roots[a.faces[a.neighbors < 0]]
    blocked[exterior[exterior >= 0]] = True
    others = (plan.zone > 0) & ~np.isin(plan.zone, p["patches"])
    blocked[wall[others[wall].any(axis=1)]] = True
    eligible = active[~blocked[active]]
    ids = np.flatnonzero(layer > 0)
    root = roots[t[ids]]
    # Each wedge template has one advancing column. Its two nodes span
    # the layer height. The other two corners lie on either end shell.
    repeated = (root[:, :, None] == root[:, None, :]).sum(axis=2) == 2
    if (root < 0).any() or not (repeated.sum(axis=1) == 2).all():
        raise ValueError("invalid advancing column")
    slot = np.full(len(t), -1, dtype=int)
    slot[ids] = root[repeated].reshape(-1, 2)[:, 0]
    return Columns(plan, roots, station, active, eligible, slot, shells)


def _reference_index(c, t, layer):
    roots, eligible, shells = c.roots, c.eligible, c.shells
    nodes = {i: [] for i in c.active}
    ids = np.flatnonzero(c.station > 0)
    for j in ids[np.argsort(c.station[ids], kind="stable")]:
        nodes[roots[j]].append(j)
    local = np.flatnonzero((layer >= 0) & np.isin(roots[t], eligible).any(axis=1))
    stars = _index(roots[t[local]], local, eligible)
    fans = _index(roots[shells], np.arange(len(shells)), eligible)
    return _IndexedColumns(**vars(c), nodes=nodes, stars=stars, fans=fans)


def _rank_candidates(rank, i, neighbors):
    """Insert i at every distinct position in the order of its neighbors."""
    lo = np.sort(rank[neighbors])
    return np.unique(np.r_[lo - 0.25, lo[-1] + 0.25, rank[i]])


def _templates(t, ids, c, rank, i, values, layer):
    """One shared order controls all adjacent triangles across every height."""
    root = c.roots[t]
    owner = c.slot[ids]
    out = np.broadcast_to(t, (len(values), *t.shape)).copy()
    # A corner on the lower-ranked side uses its advanced position.
    # Changing rank across a neighbor swaps both incident diagonal choices.
    here = root == i
    pivot = (owner == i)[:, None]
    neighbor = np.where(pivot, root, owner[:, None])
    affected = (here ^ pivot) & (c.layout.counts[neighbor] > 0)
    rows, cols = np.nonzero(affected)
    v = neighbor[rows, cols]
    levels = layer[ids[rows]]
    live = levels <= c.layout.counts[v]
    rows, cols, v, levels = (a[live] for a in (rows, cols, v, levels))
    roots = root[rows, cols]
    before = rank[i] < rank[v]
    flip = (values[:, None] < rank[v]) != before
    for k, (row, col, node, lev) in enumerate(zip(rows, cols, roots, levels)):
        start = node if lev == 1 else c.nodes[node][lev - 2]
        end = c.nodes[node][lev - 1]
        out[flip[:, k], row, col] = end if t[row, col] == start else start
    return out


def _tri_quality(x):
    u = x[:, :, 1] - x[:, :, 0]
    v = x[:, :, 2] - x[:, :, 0]
    area = np.linalg.norm(np.cross(u, v), axis=2)
    return 2 * np.sqrt(3) * area / (u * u + v * v + (u - v) ** 2).sum(axis=2)


def _angles(x):
    """Minimum interior angle margin in each positive candidate Tet4."""
    u, v, w = (x[:, :, j] - x[:, :, 0] for j in (1, 2, 3))
    a, b, c = np.cross(v, w), np.cross(w, u), np.cross(u, v)
    normals = np.stack((a, b, c, a + b + c), axis=2)
    length = np.linalg.norm(normals, axis=3, keepdims=True)
    normals /= np.where(length > 0, length, 1)
    dot = normals @ normals.swapaxes(-1, -2)
    i, j = np.triu_indices(4, 1)
    return np.degrees(np.arccos(np.minimum(1, np.abs(dot[:, :, i, j]).max(axis=2))))


def _choose(x, m, layer, p, tri=None):
    target = p["target"]
    floors, afloor, tfloor = p["limits"]
    d, q, metric = scores(x, m)
    good = (d > 0.1 * d[0]).all(axis=1)
    angles = _angles(x)
    # A reduction in poor elements may spend a small part of the
    # star mean. The aggregate floors and means are checked again below.
    win = (q[:, layer] < target).sum(axis=1) < (q[0, layer] < target).sum()
    for flag, mask in enumerate((layer, ~layer)):
        if not mask.any():
            continue
        for ar, floor in zip((q[:, mask], metric[:, mask]), floors[flag]):
            good &= ar.min(axis=1) >= max(floor, ar[0].min() * 0.97) - 1e-12
            good &= ar.mean(axis=1) >= ar[0].mean() - 1e-12 - 0.001 * win
            if not flag:
                good &= (ar < target).sum(axis=1) <= (ar[0] < target).sum()
        ang = angles[:, mask]
        good &= ang.min(axis=1) >= max(afloor[flag], ang[0].min() * 0.97) - 1e-9
        good &= (ang < 10).sum(axis=1) <= (ang[0] < 10).sum()
        good &= (ang < 5).sum(axis=1) <= (ang[0] < 5).sum()
    q = q[:, layer]
    poor = (q < target).sum(axis=1)
    merit = -poor + 0.28 * q.min(axis=1) + 0.2 * q.mean(axis=1) + 0.1 * metric[:, layer].min(axis=1)
    merit += 0.25 * angles[:, layer].min(axis=1) / 20
    if tri is not None:
        good &= tri.mean(axis=1) >= tri[0].mean() - 1e-12 - 0.002 * win
        good &= tri.min(axis=1) >= np.maximum(tfloor, 0.98 * tri[0].min()) - 1e-12
        merit += 0.1 * tri.min(axis=1) + 0.1 * tri.mean(axis=1)
    best = int(np.argmax(np.where(good, merit, -np.inf)))
    return best if good[best] and merit[best] > merit[0] + 1e-11 else 0


def _reorder(x, t, layer, field, c, rank, i, p):
    ids = c.stars[i]
    ids = ids[layer[ids] > 0]
    roots = np.unique(c.roots[t[ids]])
    neighbors = roots[(roots != i) & (c.layout.zone[roots] > 0)]
    if not len(neighbors):
        return False
    values = _rank_candidates(rank, i, neighbors)
    values = np.r_[rank[i], values[values != rank[i]]]
    trials = _templates(t[ids], ids, c, rank, i, values, layer)
    choice = _choose(x[trials], field[trials].mean(axis=2), layer[ids] > 0, p)
    if not choice:
        return False
    t[ids] = trials[choice]
    # Compress the ordering after insertion so no floating ranks accumulate.
    rank[i] = values[choice]
    rank[c.active] = np.argsort(np.argsort(rank[c.active]))
    return True


def _moves(x, ref, c, i, limit, step):
    col = np.array(c.nodes[i])
    base = ref[col[-1]] - ref[i]
    normal = base / np.linalg.norm(base)
    direction = x[col[-1]] - x[i]
    direction /= np.linalg.norm(direction)
    e = np.eye(3)[np.argmin(abs(normal))]
    u = np.cross(normal, e)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    angles = np.arange(12) * np.pi / 6
    axes = np.cos(angles[:, None]) * u + np.sin(angles[:, None]) * v
    tangent = direction / (direction @ normal) - normal
    trials = tangent + np.vstack((step * axes, 0.25 * step * axes))
    trials *= limit / np.maximum(limit, np.linalg.norm(trials, axis=1, keepdims=True))
    directions = normal + trials
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    lengths = np.linalg.norm(ref[col] - ref[i], axis=1)
    return np.concatenate((x[col][None], x[i] + directions[:, None, :] * lengths[None, :, None]))


def _replace(x, items, col, trial):
    local = np.broadcast_to(x[items], (len(trial), *items.shape, 3)).copy()
    for k, node in enumerate(col):
        local[:, items == node] = trial[:, k, None, :]
    return local


def _relax(x, t, ref, layer, field, c, i, p, sweep):
    ids = c.stars[i]
    shell = c.shells[c.fans[i]]
    limit = np.tan(np.radians(p["max_tilt_deg"]))
    trial = _moves(x, ref, c, i, limit, limit * 0.5**sweep)
    tri = _tri_quality(_replace(x, shell, c.nodes[i], trial))
    vertices = _replace(x, t[ids], c.nodes[i], trial)
    choice = _choose(vertices, field[t[ids]].mean(axis=1), layer[ids] > 0, p, tri)
    if not choice:
        return False
    x[c.nodes[i]] = trial[choice]
    return True


def _limits(x, t, layer, a, field, c):
    from .spr_metric import quality
    from .tet_angles import angle_margin

    metrics = quality(x, t, field)
    masks = (layer > 0, layer == 0)
    floors = [(a.mean_ratio[mask].min(), metrics[mask].min()) for mask in masks]
    afloor = [angle_margin(x, t[mask]).min() for mask in masks]
    tfloor = _tri_quality(x[c.shells][None]).min()
    return floors, afloor, tfloor


def worklist(t, layer, a, c, p):
    worst = np.full(len(c.layout.zone), np.inf)
    mask = layer > 0
    np.minimum.at(worst, c.roots[t[mask]].ravel(), np.repeat(a.mean_ratio[mask], 4))
    return c.eligible[np.argsort(worst[c.eligible], kind="stable")[: p["max_columns"]]]


def improve(points, cells, layer, a, field, c, p, *, regions=None):
    work = worklist(cells, layer, a, c, p)
    if p.get("backend") == "native":
        from ._native import columns as optimize_columns

        if regions is None:
            raise ValueError("native layer optimization requires physical region IDs")
        return optimize_columns(points, cells, regions, layer, field, c, work, p)

    c = _reference_index(c, cells, layer)
    x, t = points.copy(), cells.copy()
    rank = np.full(len(c.roots), -1.0, float)
    rank[c.active] = np.arange(len(c.active))
    p = dict(p, limits=_limits(x, t, layer, a, field, c))
    log = []
    for sweep in range(p["passes"]):
        flips = moves = 0
        for i in work:
            if p["reconnect"]:
                flips += int(_reorder(x, t, layer, field, c, rank, i, p))
            if p["max_tilt_deg"]:
                moves += int(_relax(x, t, points, layer, field, c, i, p, sweep))
        log.append(dict(insertions=flips, moves=moves))
        if not (flips or moves):
            break
    return x, t, c.active[np.argsort(rank[c.active])], log
