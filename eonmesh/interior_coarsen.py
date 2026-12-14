"""Conservative removal of a degree-four interior Tet4 vertex (4-to-1)."""
from dataclasses import dataclass

import numpy as np

from .cavity import admissible, oriented
from .config import number
from .quality import analyze


@dataclass(frozen=True)
class Coarsening:
    points: np.ndarray
    cells: np.ndarray
    regions: np.ndarray
    point_ids: np.ndarray  # output point -> original point, zero-based
    cell_map: np.ndarray  # original cell -> output cell, zero-based
    report: dict


def _ids(value, n, name):
    a = np.asarray(value)
    if a.ndim != 1 or (len(a) and (a.dtype.kind not in "iu"
                                   or a.min() < 0 or a.max() >= n
                                   or len(np.unique(a)) != len(a))):
        raise ValueError("invalid "+name)
    return a.astype(np.intp)


def _boundary(analysis, regions, point_ids):
    rows = []
    for f, a, b in zip(point_ids[analysis.faces], analysis.owners, analysis.neighbors):
        # Canonical cyclic rotation preserves the outward orientation.
        f = np.roll(f, -int(f.argmin()))
        rows.append((tuple(map(int, f)), int(regions[a]),
                     int(regions[b]) if b >= 0 else 0))
    return sorted(rows)


def _strict_interior(points, node, outer):
    x = points[outer]
    e = x[1:]-x[0]
    scale = float(np.max(np.abs(e)))
    if not np.isfinite(scale) or scale <= 0:
        return False
    try:
        b = np.linalg.solve((e/scale).T, (points[node]-x[0])/scale)
    except np.linalg.LinAlgError:
        return False
    w = np.r_[1-b.sum(), b]
    return bool(np.isfinite(w).all() and np.min(w) > 1e-10)


def coarsen(points, cells, regions, *, nodes=None, protected_nodes=(),
            min_quality=.05, max_operations=1000):
    """Remove disjoint interior 4-cell simplex subdivisions, no point motion.

    Only complete same-region stars with a strictly interior central
    vertex, exact original cavity boundary and improving mean ratio
    are eligible. Protect additional caller-specified feature vertices.
    No arbitrary edge contraction, topology-changing boundary operation,
    solution restriction, or anatomical label transport is implied.
    """
    p, t, r = map(np.asarray, (points, cells, regions))
    baseline = analyze(p, t, r)
    p = p.astype(float, copy=False)
    t = t.astype(np.intp, copy=False)
    floor = number(min_quality, "coarsening minimum quality")
    if floor > 1 or type(max_operations) is not int or not 1 <= max_operations <= 100000:
        raise ValueError("invalid coarsening controls")
    if len(t) > 500000:
        raise ValueError("reference coarsening limited to 500000 cells")
    n = len(p)
    protected = np.zeros(n, dtype=bool)
    protected[baseline.faces] = True
    protected[_ids(protected_nodes, n, "protected nodes")] = True
    flat = t.ravel()
    order = np.argsort(flat, kind="stable")
    count = np.bincount(flat, minlength=n)
    offsets = np.r_[0, np.cumsum(count)]
    selected = np.flatnonzero(count == 4) if nodes is None else _ids(nodes, n, "candidate nodes")
    selected = np.sort(selected)
    keys = {tuple(row) for row in np.sort(t, axis=1).tolist()}
    candidates = []
    for node in selected:
        if protected[node] or count[node] != 4:
            continue
        star = np.sort(order[offsets[node]:offsets[node+1]]//4)
        if len(np.unique(r[star])) != 1:
            continue
        old = t[star]
        outer = sorted(set(map(int, old.ravel()))-{int(node)})
        if len(outer) != 4 or tuple(outer) in keys:
            continue
        expected = {frozenset([int(node), *outer[:i], *outer[i+1:]]) for i in range(4)}
        if {frozenset(row) for row in old} != expected:
            continue
        if not _strict_interior(p, node, outer):
            continue
        new = oriented(p, [outer])
        gain = admissible(p, old, new, floor)
        if gain is not None:
            candidates.append((gain, int(node), star, new[0], set(map(int, old.ravel()))))
    accepted, occupied = [], set()
    for gain, node, star, new, verts in sorted(candidates, key=lambda a: (-a[0], a[1])):
        if occupied & verts:
            continue
        occupied.update(verts)
        accepted.append((gain, node, star, new))
        if len(accepted) >= max_operations:
            break

    def assemble(ops):
        keep = np.ones(len(t), dtype=bool)
        kp = np.ones(n, dtype=bool)
        for _, node, star, _ in ops:
            keep[star] = False
            kp[node] = False
        ids = np.flatnonzero(kp)
        inverse = np.full(n, -1, dtype=np.intp)
        inverse[ids] = np.arange(len(ids))
        out_t = np.vstack((t[keep], *(new[None] for _, _, _, new in ops)))
        out_r = np.r_[r[keep], np.asarray([r[star[0]] for _, _, star, _ in ops], dtype=r.dtype)]
        cell_map = np.empty(len(t), dtype=np.intp)
        cell_map[keep] = np.arange(keep.sum())
        for i, (_, _, star, _) in enumerate(ops, start=int(keep.sum())):
            cell_map[star] = i
        if np.any(inverse[out_t] < 0):
            raise ValueError("coarsening retained a deleted point")
        return ids, inverse[out_t], out_r, cell_map

    ids, ct, cr, cell_map = assemble(accepted)
    after = analyze(p[ids], ct, cr)
    def regional_ok():
        for key, before in baseline.report["regions"].items():
            now = after.report["regions"].get(key)
            if now is None or not np.isclose(now["volume"]["sum"], before["volume"]["sum"],
                                             rtol=1e-12, atol=0.):
                return False
            if any(now["mean_ratio"][k]+1e-12 < before["mean_ratio"][k]
                   for k in ("min", "p05", "mean")):
                return False
        return True
    if _boundary(baseline, r, np.arange(n)) != _boundary(after, cr, ids):
        raise ValueError("coarsening changed protected boundary or region interface")
    rollback = not regional_ok()
    if rollback:
        accepted = []
        ids, ct, cr, cell_map = assemble(accepted)
        after = analyze(p[ids], ct, cr)
    report = dict(format=1, operation="interior-4-to-1", candidates=len(candidates),
                  accepted=len(accepted), regional_quality_rollback=rollback,
                  removed_points=[node for _, node, _, _ in accepted],
                  operations=[dict(node=node, old_cells=star.tolist(),
                                   new_cell_original_ids=new.tolist(), min_gain=gain)
                              for gain, node, star, new in accepted],
                  before=baseline.report, after=after.report,
                  boundary_preserved=True, coordinates_moved=False,
                  field_transfer_verified=False)
    return Coarsening(p[ids].copy(), ct, cr, ids, cell_map, report)
