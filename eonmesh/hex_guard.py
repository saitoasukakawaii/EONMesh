"""Independent per-cell acceptance for fixed-connectivity proposals."""

import numpy as np

from . import hex_quality as hq
from . import hex_variational as hv


def flags(values, levels):
    """The same unrounded comparisons as hex_quality.evaluate, including all-BL patches."""
    if values.shape != (len(hq.RULES), len(levels)) or not np.isfinite(values).all():
        raise ValueError("Invalid quality fields")
    out = np.zeros((len(levels), 2), np.uint16)
    for i, (r, row) in enumerate(zip(hq.RULES, values)):
        op = {">": np.greater, ">=": np.greater_equal, "<=": np.less_equal}[r.op]
        for k, goal in enumerate((r.fsi, r.general)):
            failed = ~op(row, goal)
            if k == 0 and r.core_only:
                failed &= levels == 0
            out[failed, k] |= np.uint16(1 << i)
    return out


def guard(
    points, proposed, cells, levels=None, *, mode="each", threads=1, relative=0.2, backtracks=5
):
    """Backtrack nodes incident to failed trials, then freeze any remaining conflicts.

    A change to a point invalidates all incident checks. Every incident
    element, including cells outside the chosen subregion, is reconsidered.
    """
    v, c = hv.arrays(points, cells, threads)
    y = np.ascontiguousarray(proposed, dtype=float)
    level = np.zeros(len(c), "i4") if levels is None else np.asarray(levels)
    if (
        y.shape != v.shape
        or not np.isfinite(y).all()
        or level.shape != (len(c),)
        or level.dtype.kind not in "iu"
        or level.min() < 0
        or mode not in ("each", "fsi", "positive")
        or not 0 < relative < 1
        or type(backtracks) is not int
        or not 0 <= backtracks <= 20
    ):
        raise ValueError("Invalid candidate or acceptance mode")
    moving = np.any(v != y, axis=1)
    active = np.flatnonzero(moving[c].any(1))
    y = y.copy()
    report = dict(
        criterion=mode,
        affected=len(active),
        accepted_nodes=0,
        proposed_nodes=int(moving.sum()),
        rounds=0,
        new_fsi_pass=0,
        lost_fsi_pass=0,
        new_fsi_violations=0,
        new_general_violations=0,
    )
    if not len(active):
        return v.copy(), report
    if mode == "positive":
        for k in ("new_fsi_pass", "lost_fsi_pass", "new_fsi_violations", "new_general_violations"):
            report[k] = None
    h = c[active]
    old = hv.audit(v, h, threads)
    if old.min() <= 0.0:
        raise ValueError("Nonpositive input certificate")
    determinant = np.maximum(old[:, 4] * relative, old[:, 4].min() * (1.0 - 1.0e-11))
    s = level[active]
    if mode != "positive":
        initial = hq.measure(v, h, old)
        before = flags(initial, s)
        protected = np.minimum(0.70, initial[1].min())
        after = before.copy()
    todo = np.arange(len(active))
    for step in range(backtracks + 24):
        report["rounds"] += 1
        a = hv.audit(y, h[todo], threads)
        bad = (a[:, 4] < determinant[todo]) | (a.min(1) <= 0.0)
        if mode != "positive":
            ok = ~bad
            if ok.any():
                sel = todo[ok]
                vals = hq.measure(y, h[sel], a[ok])
                after[sel] = flags(vals, s[sel])
                bad[ok] = vals[1] < protected - 1.0e-11
                if mode == "each":
                    bad[ok] |= np.any(after[sel] & ~before[sel], axis=1)
                else:
                    bad[ok] |= (before[sel, 0] == 0) & (after[sel, 0] != 0)
        if not bad.any():
            break
        rejected = np.unique(h[todo[bad]])
        rejected = rejected[moving[rejected]]
        if not len(rejected):
            raise ValueError("Cannot reconcile original quality on frozen patch")
        if step < backtracks:
            y[rejected] = v[rejected] + 0.5 * (y[rejected] - v[rejected])
        else:
            y[rejected] = v[rejected]
            moving[rejected] = False
        touched = np.zeros(len(v), bool)
        touched[rejected] = True
        todo = np.flatnonzero(touched[h].any(1))
    else:
        # Safe fallback for a path of dependent nodal changes.
        report["fallback"] = "conflict_chain"
        return v.copy(), report
    if mode != "positive":
        report.update(
            new_fsi_pass=int(((before[:, 0] != 0) & (after[:, 0] == 0)).sum()),
            lost_fsi_pass=int(((before[:, 0] == 0) & (after[:, 0] != 0)).sum()),
            new_fsi_violations=int(np.count_nonzero(after[:, 0] & ~before[:, 0])),
            new_general_violations=int(np.count_nonzero(after[:, 1] & ~before[:, 1])),
        )
    report["accepted_nodes"] = int(np.any(y != v, axis=1).sum())
    return y, report
