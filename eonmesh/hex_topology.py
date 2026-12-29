"""Boundary-preserving cubical flips on conforming Q1 Hex8 cavities.

An n-cell corner of a four-dimensional cube may be replaced by its
complementary 8-n facets. This implements the vertex-star family, including
pillowing, inverse pillowing and the 4-to-4 star rotation. Geometry must pass
a separate test: combinatorial eligibility alone never implies feasibility.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product

import numpy as np

from . import hex_variational as hv
from .hex_quality import FACES

CUBE = np.array([0, 1, 3, 2, 4, 5, 7, 6])
LOCAL = tuple(tuple(int(b if a == i else a) for a, b in hv.EDGES if i in (a, b)) for i in range(8))


@dataclass
class Edit:
    points: np.ndarray
    cells: np.ndarray
    point_parent: np.ndarray
    cell_parent: np.ndarray
    changed: np.ndarray
    info: dict


def _facet(i, b):
    axes = [j for j in range(4) if j != i]
    return tuple(int((b << i) + sum(((j >> s) & 1) << k for s, k in enumerate(axes))) for j in CUBE)


@lru_cache(None)
def _template(n):
    k = min(n, 8 - n)
    first = [_facet(i, 0) for i in range(k)]
    second = [_facet(i, 1) for i in range(k)] + [_facet(i, b) for i in range(k, 4) for b in (0, 1)]
    return (first, second) if n <= 4 else (second, first)


@lru_cache(None)
def _symmetries():
    # All cube automorphisms, including orientation reversal.
    return [
        tuple(int(CUBE[mask ^ sum(((j >> s) & 1) << k for s, k in enumerate(order))]) for j in CUBE)
        for order in permutations(range(3))
        for mask in range(8)
    ]


def _edges(row):
    return {tuple(sorted((int(row[a]), int(row[b])))) for a, b in hv.EDGES}


def _connectivity(c):
    neighbors = {}
    for row in c:
        for a, b in _edges(row):
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
    return neighbors


def _maps(symbolic, real):
    """Recover a tesseract embedding by propagating an oriented seed facet."""
    nb = _connectivity(symbolic)
    actual = _connectivity(real)
    if len(nb) != len(actual) or sorted(map(len, nb.values())) != sorted(map(len, actual.values())):
        return
    originals = {frozenset(row) for row in real}
    if len(originals) != len(real):
        return
    for start in real:
        for perm in _symmetries():
            m = dict(zip(symbolic[0], (int(start[j]) for j in perm)))
            if any(len(nb[q]) != len(actual[p]) for q, p in m.items()):
                continue
            # For a 4D vertex at most four incident edges are possible.
            # Three already in the seed determine its fourth uniquely.
            for _ in range(4):
                extra = {}
                for k, v in m.items():
                    missing = nb[k] - m.keys()
                    if len(missing) != 1:
                        continue
                    choices = actual[v] - {m[h] for h in nb[k] if h in m}
                    if len(choices) == 1:
                        extra[next(iter(missing))] = next(iter(choices))
                if not extra:
                    break
                m.update(extra)
            if len(m) != len(nb) or len(set(m.values())) != len(m):
                continue
            if any({m[q] for q in nb[k]} != actual[v] for k, v in m.items()):
                continue
            if all(frozenset(m[q] for q in row) in originals for row in symbolic):
                yield m


def _cycle(face):
    a = tuple(int(i) for i in face)
    j = a.index(min(a))
    return a[j:] + a[:j]


def _boundary(c):
    boundary = {}
    used = set()
    for row in c:
        for f in FACES:
            q = _cycle([row[j] for j in f])
            k = tuple(sorted(q))
            if k in used:
                raise ValueError("Non-manifold cavity face")
            if k in boundary:
                if _cycle(q[::-1]) != boundary.pop(k):
                    raise ValueError("Inconsistent cavity orientation")
                used.add(k)
            else:
                boundary[k] = q
    return boundary


def _orient(v, c):
    y = v[c]
    J = np.stack(
        [
            (y[:, b] - y[:, a]).mean(1)
            for a, b in (
                ([0, 3, 4, 7], [1, 2, 5, 6]),
                ([0, 1, 4, 5], [2, 3, 6, 7]),
                ([0, 1, 2, 3], [4, 5, 6, 7]),
            )
        ],
        axis=1,
    )
    invert = np.linalg.det(J) < 0.0
    c = c.copy()
    c[invert] = c[invert][:, [4, 5, 6, 7, 0, 1, 2, 3]]
    return c


def _center_lp(v, c, new):
    """Maximize the worst Bernstein coefficient for one unknown star vertex.

    Each determinant is affine in a single moving vertex by the rank-one
    determinant update. Consequently all 27 Bernstein coefficients are too.
    """
    from scipy.optimize import linprog

    sample = np.array(list(product((0.0, 0.5, 1.0), repeat=3)))
    nodes = (CUBE[:, None] >> np.arange(3)) & 1
    N = np.where(nodes[None], sample[:, None, :], 1.0 - sample[:, None, :])
    D = (2 * nodes - 1) * N[:, :, [1, 2, 0]] * N[:, :, [2, 0, 1]]
    change = np.array([[1.0, 0.0, 0.0], [-0.5, 2.0, -0.5], [0.0, 0.0, 1.0]])
    B = np.kron(np.kron(change, change), change)
    p = v.copy()
    base = p[new].copy()
    length = float(np.max(np.ptp(p, axis=0)))

    def coeff(d):
        p[new] = base + d * length
        J = np.einsum("cni,tnj->ctij", p[c] - p[c[:, 0], None], D) / length
        return (np.linalg.det(J) @ B.T).ravel()

    r = coeff(np.zeros(3))
    G = np.stack([coeff(e) - r for e in np.eye(3)], axis=1)
    sol = linprog(
        [0.0, 0.0, 0.0, -1.0],
        A_ub=np.c_[-G, np.ones(len(r))],
        b_ub=r,
        bounds=[(-1.0, 1.0)] * 3 + [(None, None)],
        method="highs",
    )
    if sol.success:
        return base + length * sol.x[:3]
    return None


def _score(a):
    return float(a[:, 0].min()), -float(a[:, 2].max()), float(a[:, 0].mean())


def _trial(v, old, steps):
    n = len(old)
    src, dst = _template(n)
    mapping = next(_maps(src, old), None)
    if mapping is None:
        raise ValueError("Cavity does not match a corner flip")
    shared = set(mapping) & set().union(*dst)
    keep = np.array(sorted(mapping[i] for i in shared), dtype="i4")
    new_keys = sorted(set().union(*dst) - mapping.keys())
    x = np.zeros((len(keep) + len(new_keys), 3))
    x[: len(keep)] = v[keep]
    numbering = {k: int(np.searchsorted(keep, mapping[k])) for k in shared}
    numbering.update({k: len(keep) + i for i, k in enumerate(new_keys)})
    ids = np.array([[numbering[k] for k in row] for row in dst], "i4")
    rim = _boundary(old)
    rev = np.full(len(v), -1, "i4")
    rev[keep] = np.arange(len(keep))
    # Determine orientation from the shared, oriented shell alone. An
    # initially misplaced central vertex must not reverse the shell.
    shell = {tuple(sorted(rev[list(q)])): _cycle(rev[list(q)]) for q in rim.values()}
    if any(-1 in q for q in shell):
        raise ValueError("Flip would delete a boundary point")
    for j, row in enumerate(ids):
        for face in FACES:
            q = _cycle(row[face])
            key = tuple(sorted(q))
            if key in shell:
                if shell[key] != q:
                    ids[j] = row[[4, 5, 6, 7, 0, 1, 2, 3]]
                break
        else:
            # Inverse of a single-cell subdivision has a shell. The only
            # interior cell without an exposed face is the pillow center.
            if n != 1:
                raise ValueError("Unexpected interior cell")
    if n == 1:
        # Match inner faces of the new central cell to the six outer cells.
        for j, row in enumerate(ids):
            if not (row < len(keep)).any():
                q = _cycle(row[FACES[0]])
                other = [
                    _cycle(z[a])
                    for k, z in enumerate(ids)
                    if k != j
                    for a in FACES
                    if set(z[a]) == set(q)
                ]
                if other == [q]:
                    ids[j] = row[[4, 5, 6, 7, 0, 1, 2, 3]]
    if _boundary(ids) != shell:
        raise ValueError("Cavity shell mismatch")
    candidates = []
    if n <= 3:
        seed = v[[mapping[k & ~((1 << n) - 1)] for k in new_keys]]
        center = seed.mean(0)
        for ratio in (0.5, 0.35, 0.65, 0.22, 0.78):
            x[len(keep) :] = center + ratio * (seed - center)
            candidates.append(x.copy())
    elif n == 4:
        x[-1] = x[[numbering[15 ^ (1 << i)] for i in range(4)]].mean(0)
        candidates.append(x.copy())
        x[-1] = v[mapping[0]]
        candidates.append(x.copy())
        optimum = _center_lp(x, ids, len(x) - 1)
        if optimum is not None:
            x[-1] = optimum
            candidates.append(x.copy())
    else:
        candidates.append(x)
    best = None
    for p in candidates:
        a = hv.audit(p, ids)
        if np.min(a) > 0 and (best is None or _score(a) > _score(best[1])):
            best = p, a
    if best is None:
        raise ValueError("No certified physical embedding for this flip")
    p, a = best
    if new_keys and steps:
        trial, _ = hv.optimize(p, ids, np.arange(len(p)) >= len(keep), iterations=steps)
        t = hv.audit(trial, ids)
        if _score(t) > _score(a):
            p, a = trial, t
    return keep, p, ids, a


def selection(indices, n):
    ids = np.asarray(indices)
    if (
        ids.ndim != 1
        or not len(ids)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= n
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Expected distinct valid cell indices")
    return np.sort(ids.astype("i4"))


def _admissible(v, c, selected, levels, zones, pinned, steps):
    if not 1 <= len(selected) <= 7:
        raise ValueError("Select 1 to 7 cells for a corner flip")
    if type(steps) is not int or not 0 <= steps <= 1000:
        raise ValueError("Invalid local iteration count")
    if levels is not None and (
        np.shape(levels) != (len(c),) or np.any(np.asarray(levels)[selected] != 0)
    ):
        raise ValueError("Only core cells may be reconnected")
    if zones is not None and (
        np.shape(zones) != (len(c),) or len(np.unique(np.asarray(zones)[selected])) != 1
    ):
        raise ValueError("Cavity crosses a zone interface")
    if pinned is not None and (
        np.shape(pinned) != (len(v),) or np.asarray(pinned).dtype.kind != "b"
    ):
        raise ValueError("Expected a boolean pin mask")
    patch = c[selected]
    local, inv = np.unique(patch.ravel(), return_inverse=True)
    sub = inv.reshape(-1, 8)
    before = hv.audit(v[local], sub)
    if before.min() <= 0.0:
        raise ValueError("Uncertified input cavity")
    keep, p, ids, after = _trial(v[local], sub, steps)
    if not np.isclose(before[:, 1].sum(), after[:, 1].sum(), rtol=1.0e-10, atol=0.0):
        raise ValueError("Patch volume changed")
    rim = local[keep]
    removed = np.setdiff1d(local, rim)
    if pinned is not None and np.asarray(pinned)[removed].any():
        raise ValueError("Would remove a protected point")
    return rim, removed, p[len(keep) :], ids, before, after


def _apply(v, c, changes):
    erase = np.zeros(len(v), bool)
    replaced = np.zeros(len(c), bool)
    extra = []
    updated = []
    parents = []
    details = []
    offset = len(v)
    owner = np.full(len(v), -1, "i4")
    for selected, (rim, removed, added, ids, before, after) in changes:
        if np.any(replaced[selected]) or np.any(owner[rim] != -1):
            raise ValueError("Overlapping replacement cavities")
        owner[rim] = len(updated)
        erase[removed] = True
        replaced[selected] = True
        extra.append(added)
        updated.append(np.r_[rim, np.arange(offset, offset + len(added), dtype="i4")][ids])
        parents.extend([selected[0]] * len(ids))
        offset += len(added)
        details.append(
            dict(
                old_cells=selected.tolist(),
                new_count=len(ids),
                sj_before=_score(before)[0],
                sj_after=_score(after)[0],
            )
        )
    if not changes:
        return Edit(
            v.copy(),
            c.copy(),
            np.arange(len(v)),
            np.arange(len(c)),
            np.zeros(len(c), bool),
            dict(changes=[]),
        )
    if erase[c[~replaced]].any():
        raise ValueError("An interior vertex is still used outside its cavity")
    # A reverse 5:3 flip can introduce an interior edge between two rim
    # vertices. Verify intersections with actual outside cells, not only
    # the boundary edge set. Complete faces must also have opposite cycles.
    for start in range(0, len(c), 100000):
        end = start + 100000
        outer = c[start:end][~replaced[start:end]]
        owners = owner[outer]
        for row, groups in zip(outer[(owners >= 0).sum(1) > 1], owners[(owners >= 0).sum(1) > 1]):
            for g in set(groups) - {-1}:
                for q in updated[g]:
                    overlap = set(row).intersection(q)
                    if len(overlap) < 2:
                        continue
                    if len(overlap) == 2 and tuple(sorted(overlap)) in _edges(q) & _edges(row):
                        continue
                    if len(overlap) == 4:
                        key = tuple(sorted(overlap))
                        a = _boundary([row]).get(key)
                        b = _boundary([q]).get(key)
                        if a and b and a == _cycle(b[::-1]):
                            continue
                    raise ValueError("Nonconforming intersection with an outside cell")
    if offset >= 2**31:
        raise ValueError("Point count exceeds int32 range")
    retained = np.flatnonzero(~erase).astype("i4")
    point_parent = np.r_[retained, np.full(offset - len(v), -1, "i4")]
    mapping = np.full(offset, -1, "i4")
    mapping[np.r_[retained, np.arange(len(v), offset)]] = np.arange(len(point_parent))
    new_c = mapping[np.vstack([c[~replaced], *updated])]
    if new_c.min() < 0:
        raise ValueError("Cavities conflict at a deleted point")
    point = np.vstack([v[~erase], *extra])
    changed = np.arange(len(new_c)) >= len(c) - replaced.sum()
    return Edit(
        point,
        new_c,
        point_parent,
        np.r_[np.flatnonzero(~replaced), np.array(parents)],
        changed,
        dict(changes=details),
    )


def flip(points, cells, indices, *, levels=None, zones=None, pinned=None, steps=8):
    """Explicit 1:7, 2:6, 3:5, 4:4 or inverse exchange.

    The selected cells must be an embedded subcomplex of a conforming
    mesh. Selection is explicit: this permits quality-neutral refinement.
    New vertices have parent -1. The representative parent of a replacement
    cell is only suitable for labels constant on the complete old patch.
    """
    v, c = hv.arrays(points, cells)
    chosen = selection(indices, len(c))
    trial = _admissible(v, c, chosen, levels, zones, pinned, steps)
    return _apply(v, c, [(chosen, trial)])


def _groups(v, c, fixed, selected):
    """Dual entities of dimension 0..3 whose vertices have cell degree four."""
    eligible = (np.bincount(c.ravel(), minlength=len(v)) == 4) & ~fixed
    if selected is not None:
        ok = np.zeros(len(v), bool)
        ok[c[selected]] = True
        eligible &= ok
    rows, cols = np.nonzero(eligible[c])
    if not len(rows):
        return
    order = np.argsort(c[rows, cols], kind="stable")
    star = {
        int(k): tuple(map(int, z))
        for k, z in zip(np.flatnonzero(eligible), rows[order].reshape(-1, 4))
    }
    multiple = np.flatnonzero(np.bincount(rows, minlength=len(c)) >= 2)
    extra = set()
    for row in c[multiple]:
        for subset in (*hv.EDGES, *FACES, np.arange(8)):
            if eligible[row[subset]].all():
                group = tuple(sorted({i for u in row[subset] for i in star[u]}))
                if len(group) in (5, 6, 7):
                    extra.add(group)
    for candidate in sorted(extra, key=lambda a: (-len(a), a)):
        yield np.array(candidate, dtype="i4")
    for z in star.values():
        yield np.array(z, dtype="i4")


def _defect_delta(net, old, rim, updated):
    """Exact change in the sum of squared interior valence defects."""
    from collections import Counter

    old_edges = Counter(e for row in old for e in _edges(row))
    new_edges = Counter(e for row in updated for e in _edges(row))
    total, outer = net.query(list(old_edges))
    actual = {e: (int(k), bool(b)) for e, k, b in zip(old_edges, total, outer)}
    delta = 0
    for e, m in new_edges.items():
        a, b = e
        if b >= len(rim):
            delta += (m - 4) ** 2
            continue
        key = tuple(sorted((int(rim[a]), int(rim[b]))))
        if key not in actual:
            delta += (m - 4) ** 2
        else:
            degree, boundary = actual[key]
            if not boundary:
                delta += (degree - old_edges[key] + m - 4) ** 2
            old_edges[key] = 0
    for e, (degree, boundary) in actual.items():
        if boundary:
            continue
        delta -= (degree - 4) ** 2
        if old_edges[e] and degree > old_edges[e]:
            delta += (degree - old_edges[e] - 4) ** 2
    return delta


def reconstruct(
    points,
    cells,
    *,
    faces=None,
    levels=None,
    zones=None,
    pinned=None,
    selected=None,
    objective="quality",
    budget=250,
    steps=6,
    net=None,
):
    """Greedy, disjoint certified cavity exchanges, including inverse pillows.

    Quality can be prioritized or the *actual* interior valence defect.
    Both modes reject any increased per-criterion count, a worse sub-target
    minimum scaled Jacobian or an increased global network defect.
    """
    from collections import Counter

    from .hex_guard import flags
    from .hex_quality import measure
    from .hex_singular import network

    v, c = hv.arrays(points, cells)
    if (
        objective not in ("quality", "singular")
        or type(budget) is not int
        or budget < 1
        or type(steps) is not int
        or not 0 <= steps <= 1000
    ):
        raise ValueError("Invalid reconstruction controls")
    if net is None:
        net = network(v, c, faces)
    fixed = net.on_surface.copy()
    if pinned is not None:
        if np.shape(pinned) != fixed.shape or np.asarray(pinned).dtype.kind != "b":
            raise ValueError("Invalid pin mask")
        fixed |= pinned
    if levels is not None:
        if np.shape(levels) != (len(c),):
            raise ValueError("Invalid layer labels")
        fixed[c[np.asarray(levels) > 0]] = True
    if zones is not None and np.shape(zones) != (len(c),):
        raise ValueError("Invalid zone labels")
    if selected is not None:
        selected = selection(selected, len(c))
    trials = 0
    reasons = Counter()
    choices = []
    for group in _groups(v, c, fixed, selected):
        if trials >= budget:
            break
        trials += 1
        try:
            trial = _admissible(v, c, group, levels, zones, fixed, steps)
        except ValueError as exc:
            reasons[str(exc)] += 1
            continue
        rim, removed, added, ids, old, new = trial
        delta = _defect_delta(net, c[group], rim, ids)
        if delta > 0 or (objective == "singular" and delta >= 0):
            reasons["valence"] += 1
            continue
        old_id, old_cell = np.unique(c[group].ravel(), return_inverse=True)
        a = measure(v[old_id], old_cell.reshape(-1, 8), old)
        b = measure(np.vstack([v[rim], added]), ids, new)
        gain = float(b[1].min() - a[1].min())
        if b[1].min() < min(0.7, a[1].min()) - 1.0e-10:
            reasons["scaled_jacobian"] += 1
            continue

        def count(q):
            mask = flags(q, np.zeros(q.shape[1], int))
            return np.r_[
                np.count_nonzero(mask, axis=0),
                [np.count_nonzero(mask[:, j] & (1 << i)) for i in range(len(q)) for j in range(2)],
            ]

        wins = count(a) - count(b)
        if np.min(wins) < 0 or not (delta < 0 or gain > 1.0e-7 or wins[0] > 0):
            reasons["quality"] += 1
            continue
        key = (
            (int(wins[0]), gain, -delta) if objective == "quality" else (-delta, int(wins[0]), gain)
        )
        choices.append((key, group, trial, delta))
    changes = []
    taken = np.zeros(len(v), bool)
    drop = 0
    for _, group, trial, delta in sorted(choices, key=lambda item: item[0], reverse=True):
        if np.any(taken[c[group]]):
            reasons["overlap"] += 1
            continue
        taken[c[group]] = True
        changes.append((group, trial))
        drop -= delta
    result = _apply(v, c, changes)
    result.info.update(
        candidates=trials,
        accepted=len(changes),
        objective=objective,
        rejected=dict(reasons),
        irregularity_reduction=int(drop),
    )
    return result
