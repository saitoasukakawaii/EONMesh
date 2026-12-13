"""Deterministic, bounded geometric Tet4 vertex relocation (no PDE solver).

Only interior vertices of a single material move. Every trial is accepted
against the incident star; no topology, label or boundary modification.
"""
import numpy as np

from .config import keys, number
from .quality import _metrics, analyze

BEFORE = "repair_before.vtu"
REPORT = "repair.json"


def settings(config):
    keys(config, (), ("target", "passes", "max_moves", "min_relative_volume"))
    target = number(config.get("target", .45), "repair target")
    floor = number(config.get("min_relative_volume", .01), "repair relative volume floor")
    passes, moves = config.get("passes", 3), config.get("max_moves", 2000)
    if target > 1 or floor > 1 or type(passes) is not int or not 1 <= passes <= 20:
        raise ValueError("invalid repair target, relative volume or passes")
    if type(moves) is not int or not 1 <= moves <= 100000:
        raise ValueError("repair max_moves must be in [1,100000]")
    return dict(target=target, passes=passes, max_moves=moves, min_relative_volume=floor)


def _locked(points, cells, regions, anatomy):
    labels = anatomy if anatomy is not None else regions
    a = analyze(points, cells, labels)
    incidence = np.unique(np.column_stack((cells.ravel(), np.repeat(labels, 4))), axis=0)
    junction = np.flatnonzero(np.bincount(incidence[:, 0], minlength=len(points)) > 1)
    return np.union1d(a.faces.ravel(), junction)


def _dominates(new, old, tolerance=1e-12):
    """Weak supermajorization: the sum of the k worst qualities never drops."""
    delta = np.cumsum(np.sort(new) - np.sort(old))
    return bool(np.all(delta >= -tolerance * np.arange(1, len(delta) + 1)))


def verify_geometry(old, new, cells, regions, anatomy, config):
    p = settings(config)
    a, b = analyze(old, cells, regions), analyze(new, cells, regions)
    fixed = _locked(old, cells, regions, anatomy)
    if not np.array_equal(old[fixed], new[fixed]):
        raise ValueError("repair moved a locked exterior/material vertex")
    if np.any(b.volumes < p["min_relative_volume"] * a.volumes):
        raise ValueError("repair cell volume below relative floor")
    # Lower-tail cumulative dominance on each accepted move preserves sums
    # of worst-k qualities, not each individual cell's quality.
    labels = regions if anatomy is None else anatomy
    for tag in np.unique(labels):
        mask = labels == tag
        if not _dominates(b.mean_ratio[mask], a.mean_ratio[mask]):
            raise ValueError("repair degraded a material quality distribution")
        if abs(b.volumes[mask].sum() / a.volumes[mask].sum() - 1) > 2e-10:
            raise ValueError("repair changed material volume")
    return a, b, fixed


def relocate(points, cells, regions, anatomy, config):
    p = settings(config)
    base = np.asarray(points, dtype=float)
    cells = np.asarray(cells)
    points = base.copy()
    initial = analyze(base, cells, regions)
    volumes, ratios = initial.volumes.copy(), initial.mean_ratio.copy()
    fixed = _locked(base, cells, regions, anatomy)
    free = np.ones(len(points), dtype=bool)
    free[fixed] = False
    # One CSR-like vertex-to-cell incidence; no repeated full mesh scans.
    flat = cells.ravel()
    order = np.argsort(flat, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(flat, minlength=len(points)))]
    accepted, visited, passes = 0, 0, 0
    for _ in range(p["passes"]):
        bad = np.flatnonzero(ratios < p["target"])
        if not len(bad) or visited >= p["max_moves"]:
            break
        candidates = np.unique(cells[bad])
        candidates = candidates[free[candidates]]
        if not len(candidates):
            break
        priority = np.full(len(points), np.inf)
        np.minimum.at(priority, cells[bad].ravel(), np.repeat(ratios[bad], 4))
        candidates = candidates[np.lexsort((candidates, priority[candidates]))]
        changed = 0
        passes += 1
        for node in candidates:
            if visited >= p["max_moves"]:
                break
            visited += 1
            star = order[offsets[node]:offsets[node + 1]] // 4
            local_cells = cells[star]
            if ratios[star].min() >= p["target"]:
                continue
            # Compact star geometry avoids copying the full point array per trial.
            ids, local = np.unique(local_cells.ravel(), return_inverse=True)
            local = local.reshape(-1, 4)
            xyz = points[ids].copy()
            idx = int(np.searchsorted(ids, node))
            old = xyz[idx].copy()
            neighbors = xyz[np.arange(len(ids)) != idx]
            other = local[local != idx].reshape(-1, 3)
            face_centers = xyz[other].mean(axis=1)
            weights = 1 / np.maximum(ratios[star], 1e-6) ** 2
            targets = (neighbors.mean(axis=0), np.average(face_centers, axis=0, weights=weights))
            baseline = np.sort(ratios[star])
            score = (float(baseline[0]), float(baseline.mean()))
            best, best_v, best_q = None, None, None
            for target in targets:
                for step in (1., .5, .25, .125):
                    xyz[idx] = old + step * (target - old)
                    try:
                        with np.errstate(over="raise", invalid="raise", divide="raise"):
                            v, q = _metrics(xyz, local)
                    except (ValueError, FloatingPointError):
                        continue
                    if np.any(v < p["min_relative_volume"] * initial.volumes[star]):
                        continue
                    ranked = np.sort(q)
                    if not _dominates(ranked, baseline, tolerance=1e-14):
                        continue
                    candidate_score = (float(ranked[0]), float(ranked.mean()))
                    if candidate_score[0] > score[0] + 1e-12:
                        best, best_v, best_q = xyz[idx].copy(), v, q
                        score = candidate_score
            if best is not None:
                points[node], volumes[star], ratios[star] = best, best_v, best_q
                accepted += 1
                changed += 1
        if not changed:
            break
    a, b, fixed = verify_geometry(base, points, cells, regions, anatomy, p)
    return points, b, {"format": 1, "settings": p, "attempted_moves": visited,
                       "accepted_moves": accepted, "passes_executed": passes,
                       "locked_nodes": len(fixed),
                       "moved_nodes": int(np.count_nonzero(np.any(points != base, axis=1))),
                       "before": a.report, "after": b.report}


def write(directory, points, cells, regions, anatomy, tags, a, config):
    from .adapt_guard import snapshot
    from .bundle import _write_json

    snapshot(directory / BEFORE, (points, cells, regions, a, tags), anatomy=anatomy)
    candidate, result, receipt = relocate(points, cells, regions, anatomy, config)
    _write_json(directory / REPORT, receipt)
    return candidate, result


def verify(directory, points, cells, regions, anatomy, tags, config):
    from .adapt_guard import read_snapshot
    from .bundle import _consistent, _read
    from .config import load_json

    old, old_cells, old_regions, _, old_tags = read_snapshot(directory / BEFORE)
    if not (np.array_equal(cells, old_cells) and np.array_equal(regions, old_regions)
            and np.array_equal(tags, old_tags)):
        raise ValueError("repair changed topology or physical labels")
    snapshot_mesh = _read(directory / BEFORE)
    recorded_anatomy = snapshot_mesh.cell_data.get("AnatomyID")
    if ((anatomy is None) != (recorded_anatomy is None) or
            (anatomy is not None and not np.array_equal(recorded_anatomy[1], anatomy))):
        raise ValueError("repair changed anatomy labels")
    a, b, fixed = verify_geometry(old, points, cells, regions, anatomy, config)
    receipt = load_json(directory / REPORT)
    p = settings(config)
    moved = int(np.count_nonzero(np.any(points != old, axis=1)))
    if (receipt.get("format") != 1 or receipt.get("settings") != p
            or receipt.get("locked_nodes") != len(fixed) or receipt.get("moved_nodes") != moved
            or any(type(receipt.get(k)) is not int for k in
                   ("accepted_moves", "attempted_moves", "passes_executed"))
            or not 0 <= moved <= receipt["accepted_moves"] <= receipt["attempted_moves"] <= p["max_moves"]
            or not 0 <= receipt["passes_executed"] <= p["passes"]
            or not _consistent(receipt["before"], a.report)
            or not _consistent(receipt["after"], b.report)):
        raise ValueError("repair receipt disagrees with independently reconstructed mesh")
