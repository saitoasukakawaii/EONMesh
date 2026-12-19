"""Bounded, count-preserving Growing Small Polyhedron Reconnection (G-SPR)."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

import numpy as np

from .quality import _tet_face_order
from .schema import keys, number
from .spr_metric import acceptable, quality, scores, smooth
from .tet_angles import angle_margin


def settings(config):
    defaults = dict(
        passes=1,
        max_seeds=1000,
        max_vertices=8,
        max_states=256,
        target=0.65,
        ratio=1.5,
        decay=1.0,
        reconnect=True,
        smooth=True,
        regions=[10, 20],
    )
    keys(config, (), (*defaults, "backend"))
    p = {**defaults, **config}
    for k, low, high in (
        ("passes", 1, 10),
        ("max_seeds", 1, 100000),
        ("max_vertices", 6, 10),
        ("max_states", 1, 10000),
    ):
        if type(p[k]) is not int or not low <= p[k] <= high:
            raise ValueError(f"spr.{k} must be an integer in [{low}, {high}]")
    for k in ("ratio", "decay", "target"):
        number(p[k], "spr." + k)
    if not 1 <= p["ratio"] <= 10 or p["target"] > 1:
        raise ValueError("spr requires ratio in [1,10] and target in (0,1]")
    if any(type(p[k]) is not bool for k in ("reconnect", "smooth")) or not (
        p["reconnect"] or p["smooth"]
    ):
        raise ValueError("enable spr.reconnect and/or spr.smooth")
    if p.get("backend", "python") not in ("python", "native"):
        raise ValueError("spr.backend must be python or native")
    if p.get("backend") == "native" and not p["reconnect"]:
        raise ValueError("native SPR requires reconnect=true")
    r = p["regions"]
    if (
        not isinstance(r, list)
        or not r
        or any(type(i) is not int or i not in (10, 20) for i in r)
        or len(set(r)) != len(r)
    ):
        raise ValueError("spr.regions must select fluid (10) and/or solid (20)")
    return p


def locks(cells, regions, a, layer, p, n):
    skip = ~np.isin(regions, p["regions"])
    if layer is not None:
        skip |= layer > 0
    fixed = np.zeros(n, dtype=bool)
    fixed[a.faces] = True
    fixed[cells[skip]] = True
    return skip, fixed


def _adjacency(t, regions, skip):
    order, paired = _tet_face_order(t)
    i, j = order[:-1][paired] // 4, order[1:][paired] // 4
    ok = (regions[i] == regions[j]) & ~skip[i] & ~skip[j]
    result = defaultdict(set)
    for u, v in zip(i[ok].tolist(), j[ok].tolist()):
        result[u].add(v)
        result[v].add(u)
    return result


def _grow(seed, vertices, adj, q, limit, blocked):
    """Add the most connected opposite vertex, then saturate through faces."""
    patch = {seed}
    nodes = set(vertices[seed])
    fringe = adj[seed] - blocked
    while fringe and len(nodes) < limit:
        exposure = defaultdict(list)
        for i in sorted(fringe):
            (v,) = vertices[i] - nodes
            exposure[v].append(q[i])
        vertex = min(exposure, key=lambda v: (-len(exposure[v]), sum(exposure[v]), v))
        nodes.add(vertex)
        while True:
            extra = {i for i in fringe if vertices[i] <= nodes}
            if not extra:
                break
            patch.update(extra)
            for i in extra:
                fringe.update(adj[i])
            fringe.difference_update(patch, blocked)
        if len(nodes) >= 6 and len(patch) >= 4:
            yield sorted(patch), sorted(nodes)


@lru_cache(maxsize=6)
def _subsets(n):
    return np.array(list(combinations(range(n), 4)))


def _faces(row):
    # Signed base-16 keys encode orientation for <=10 local vertex indices.
    def orient(a, b, c):
        negative = (a > b) ^ (a > c) ^ (b > c)
        i, j, k = sorted((a, b, c))
        key = 256 * i + 16 * j + k
        return -key if negative else key

    a, b, c, d = row
    return (orient(b, c, d), -orient(a, c, d), orient(a, b, d), -orient(a, b, c))


def _shell(rows):
    shell = set()
    for row in rows:
        for face in _faces(row):
            if -face in shell:
                shell.remove(-face)
            else:
                shell.add(face)
    # Skip pinched, multiply connected or non-spherical boundaries.
    edges = Counter()
    for key in map(abs, shell):
        edges.update(combinations((key // 256, (key // 16) % 16, key % 16), 2))
    if (
        not edges
        or set(edges.values()) != {2}
        or len(set().union(*edges)) - len(edges) + len(shell) != 2
    ):
        return None
    return shell


def _search(shell, faces, quality_values, size, lower, max_states, admit):
    """Fill the oriented front, branching first on the most constrained triangle."""
    options = defaultdict(list)
    for i in np.argsort(-quality_values, kind="stable").tolist():
        if not any(-f in shell for f in faces[i]):
            for f in faces[i]:
                options[f].append(i)
    best = None
    states = 0

    def visit(front, closed, chosen, minimum):
        nonlocal best, lower, states
        if states >= max_states or minimum <= lower or len(front) > 4 * (size - len(chosen)):
            return
        states += 1
        if not front:
            if len(chosen) == size and admit(chosen):
                best, lower = chosen, minimum
            return
        key = min(front, key=lambda f: (len(options[f]), f))
        for i in options[key]:
            if states >= max_states or quality_values[i] <= lower:
                break
            ff = faces[i]
            if any(abs(f) in closed or -f in front for f in ff):
                continue
            # Shared front faces close permanently. Other faces expose
            # their reverse orientation to the remaining unfilled volume.
            rest = {-f for f in ff if f not in front}
            done = {abs(f) for f in ff if f in front}
            visit(
                (front.difference(ff)) | rest,
                closed | done,
                chosen + [i],
                min(minimum, quality_values[i]),
            )

    visit(shell, set(), [], np.inf)
    return best, states


def _reconnect(x, old, nodes, field, incidence, p):
    # Index all potential Tet4 by increasing local vertex IDs. Reverse
    # signed faces as well as connectivity when the determinant is negative.
    ids = np.asarray(nodes)
    X = x[ids]
    local = np.searchsorted(ids, old)
    shell = _shell(local.tolist())
    if not shell:
        return None, 0
    all_t = _subsets(len(ids))
    d, q, mq = scores(X[all_t], field[ids[all_t]].mean(axis=1))
    old_d, oq, om = scores(x[old], field[old].mean(axis=1))
    bound = om.min() + 1e-9
    ok = (mq > bound) & (q >= oq.min() - 1e-12) & (abs(d) > 0) & (abs(d) < old_d.sum())
    if ok.sum() < len(old):
        return None, 0
    indices = np.nonzero(ok)[0]
    choices = all_t[indices].copy()
    neg = d[indices] < 0
    choices[neg, :2] = choices[neg, 1::-1]
    faces = [_faces(row) for row in choices.tolist()]
    angles = None

    def admit(selected):
        nonlocal angles
        take = indices[selected]
        if (
            not acceptable(q[take], oq)
            or not acceptable(mq[take], om)
            or not np.isclose(abs(d[take]).sum(), old_d.sum(), rtol=1e-11, atol=0)
        ):
            return False
        proposal = choices[selected]
        if len(np.unique(proposal)) != len(nodes):
            return False
        # New interior edges may not also occur outside this cavity.
        old_edges = {e for row in np.sort(local, axis=1).tolist() for e in combinations(row, 2)}
        for i in take:
            for u, v in combinations(all_t[i].tolist(), 2):
                if (u, v) not in old_edges and not incidence[nodes[u]].isdisjoint(
                    incidence[nodes[v]]
                ):
                    return False
        if angles is None:
            angles = angle_margin(X, local)
        updated = angle_margin(X, proposal)
        return updated.min() >= angles.min() - 1e-10 and (updated < 10).sum() <= (angles < 10).sum()

    result, states = _search(shell, faces, mq[indices], len(old), bound, p["max_states"], admit)
    if result is None:
        return None, states
    return ids[choices[result]], states


def _pass(points, tets, regions, skip, field, p, stats):
    values = quality(points, tets, field)
    seeds = np.flatnonzero(~skip & (values < p["target"]))
    seeds = seeds[np.argsort(values[seeds], kind="stable")[: p["max_seeds"]]]
    if not len(seeds):
        return
    adj = _adjacency(tets, regions, skip)
    vertices = [set(t) for t in tets.tolist()]
    incidence = defaultdict(set)
    for i, row in enumerate(vertices):
        for node in row:
            incidence[node].add(i)
    # Each original cell may participate in only one accepted cavity per
    # sweep, so adjacency among remaining cells stays valid.
    blocked = set()
    for seed in seeds.tolist():
        if seed in blocked:
            continue
        stats["seeds"] += 1
        for patch, nodes in _grow(seed, vertices, adj, values, p["max_vertices"], blocked):
            old = tets[patch]
            new, states = _reconnect(points, old, nodes, field, incidence, p)
            stats["searches"] += 1
            stats["states"] += states
            stats["limited"] += int(states == p["max_states"])
            if new is None:
                continue
            # Preserve cell indices for common tetrahedra, even when the
            # order or cyclic orientation in the search solution differs.
            rows = {tuple(sorted(row)): row for row in new.tolist()}
            changed = [i for i in patch if rows.pop(tuple(sorted(vertices[i])), None) is None]
            for i, row in zip(changed, rows.values()):
                for v in vertices[i]:
                    incidence[v].remove(i)
                for v in row:
                    incidence[v].add(i)
                tets[i] = row
            blocked.update(patch)
            stats["cavities"] += 1
            stats["replaced"] += len(changed)
            stats["over_four"] += int(len(changed) > 4)
            break


def improve(points, cells, regions, analysis, layer, field, options):
    """Return independent arrays. Cell slots retain region and layer IDs."""
    p = settings(options)
    x = points.astype(float, copy=True)
    t = cells.copy()
    skip, fixed = locks(t, regions, analysis, layer, p, len(x))
    reconnect = _pass
    if p.get("backend") == "native":
        from ._native import reconnect

    history = []
    for _ in range(p["passes"]):
        stats = dict(
            seeds=0, searches=0, states=0, limited=0, cavities=0, replaced=0, over_four=0, moves=0
        )
        if p["reconnect"]:
            reconnect(x, t, regions, skip, field, p, stats)
        if p["smooth"]:
            stats["moves"] = smooth(x, t, field, fixed, p["target"])
        history.append(stats)
        if not (stats["moves"] or stats["cavities"]):
            break
    return x, t, history
