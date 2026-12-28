"""Deterministic, bounded geometric Tet4 vertex relocation (no PDE solver).

Only interior vertices of a single material move. Every trial is accepted
against the incident star; no topology, label or boundary modification.
"""
import numpy as np

from . import tet_smoothing
from .quality import _metrics, analyze
from .schema import keys, number

BEFORE = "repair_before.vtu"
REPORT = "repair.json"


def settings(config):
    keys(config, (), ("target", "passes", "max_moves", "min_relative_volume", "angle_target_deg",
                      "regions", "boundaries", "rings", *tet_smoothing.OPTIONS))
    target = number(config.get("target", .45), "repair target")
    floor = number(config.get("min_relative_volume", .01), "repair relative volume floor")
    passes, moves = config.get("passes", 3), config.get("max_moves", 2000)
    if target > 1 or floor > 1 or type(passes) is not int or not 1 <= passes <= 20:
        raise ValueError("invalid repair target, relative volume or passes")
    if type(moves) is not int or not 1 <= moves <= 100000:
        raise ValueError("repair max_moves must be in [1,100000]")
    out = dict(target=target, passes=passes, max_moves=moves, min_relative_volume=floor)
    out.update(tet_smoothing.controls(config))
    for key in ("regions", "boundaries"):
        if key in config:
            ids = config[key]
            if (not isinstance(ids, list) or not ids or any(type(i) is not int or i < 1 for i in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError(f"repair.{key} requires distinct positive integer IDs")
            out[key] = sorted(ids)
    if "rings" in config and "boundaries" not in config:
        raise ValueError("repair.rings requires boundaries")
    if "boundaries" in config:
        rings = config.get("rings", 1)
        if type(rings) is not int or not 1 <= rings <= 128:
            raise ValueError("repair.rings must be an integer in [1,128]")
        out["rings"] = rings
    if "angle_target_deg" in config:
        angle = number(config["angle_target_deg"], "repair angle target")
        if not 0 < angle <= 70:
            raise ValueError("repair angle target must be in (0,70] degrees")
        out["angle_target_deg"] = angle
    return out


def _locked(points, cells, regions, anatomy):
    labels = anatomy if anatomy is not None else regions
    a = analyze(points, cells, labels)
    incidence = np.unique(np.column_stack((cells.ravel(), np.repeat(labels, 4))), axis=0)
    junction = np.flatnonzero(np.bincount(incidence[:, 0], minlength=len(points)) > 1)
    locked = np.union1d(a.faces.ravel(), junction)
    if anatomy is not None:
        # Both physical regions and finer anatomy can carry protected interfaces.
        locked = np.union1d(locked, _locked(points, cells, regions, None))
    return locked


def _dominates(new, old, tolerance=1e-12):
    """Weak supermajorization: the sum of the k worst qualities never drops."""
    delta = np.cumsum(np.sort(new) - np.sort(old))
    return bool(np.all(delta >= -tolerance * np.arange(1, len(delta) + 1)))


def _fixed(points, cells, regions, anatomy, analysis, tags, p, protected=None):
    """Intersect the material selection with physical-patch vertex neighborhoods."""
    fixed = _locked(points, cells, regions, anatomy)
    if protected is not None:
        ids = np.asarray(protected)
        if (ids.dtype.kind not in "iu" or not ids.size or ids.min() < 0 or ids.max() >= len(points)):
            raise ValueError("invalid protected repair nodes")
        fixed = np.union1d(fixed, ids.astype(np.intp))
    if "wcn" in p:
        mask = tet_smoothing.wcn_mask(points, cells, p["wcn"])
        selected = np.zeros(len(points), dtype=bool)
        selected[cells[mask]] = True
        fixed = np.union1d(fixed, np.flatnonzero(~selected))
    if "freeze_edge_ratio" in p:
        radii = tet_smoothing.edge_limits(points, cells, p)
        fixed = np.union1d(fixed, np.flatnonzero(radii == 0))
    if "regions" not in p and "boundaries" not in p:
        return fixed
    selected = set(p.get("regions", np.unique(regions)))
    if not selected.issubset(regions):
        raise ValueError("repair.regions contains an unknown volume ID")
    allowed = np.zeros(len(points), dtype=bool)
    if "boundaries" not in p:
        allowed[cells[np.isin(regions, list(selected))]] = True
    else:
        if tags is None or np.shape(tags) != (len(analysis.faces),):
            raise ValueError("repair.boundaries requires physical tags for the source faces")
        seeds = {}
        for tag in p["boundaries"]:
            # The shared face occurs once in the global array, owned by fluid
            # (3). Its opposite orientation in the solid MSH carries tag 13.
            if tag == 13:
                mask = analysis.neighbors >= 0
                owners = analysis.neighbors
            else:
                mask = np.asarray(tags) == tag
                owners = analysis.owners
            if not mask.any():
                raise ValueError(f"unknown repair boundary {tag}")
            for region in np.unique(regions[owners[mask]]):
                if region not in selected:
                    raise ValueError(f"boundary {tag} outside selected repair regions")
                seed = seeds.setdefault(region, np.zeros(len(points),dtype=bool))
                seed[analysis.faces[mask & (regions[owners] == region)]] = True
        for region, seed in seeds.items():
            part = cells[regions == region]
            for _ in range(p["rings"]):
                adjacent = part[seed[part].any(axis=1)]
                seed[adjacent] = True
            allowed |= seed
    allowed[fixed] = False
    return np.flatnonzero(~allowed)


def _quality_target(vertex, opposite, ratios):
    """Try to improve all sums of the k worst qualities in a selected star.

    The log-volume gradient is the opposite-face normal divided by signed
    height. Scale by the shortest incident edge before backtracking.
    """
    a,b,c = (opposite-vertex).transpose(1,0,2)
    normal = np.cross(b-a, c-a)
    height = -np.einsum("ij,ij->i", a, normal)
    edges = np.stack((a,b,c,b-a,c-b,a-c))
    lengths2 = np.einsum("ijk,ijk->ij", edges, edges)
    grad = (2/3)*normal/height[:,None] + 2*(a+b+c)/lengths2.sum(axis=0)[:,None]
    # Each prefix gradient is a linearized version of a _dominates check.
    # Seek a common ascent direction by taking the shortest segment step
    # toward the least aligned unit gradient. The exact trial checks below
    # still handle ties, changes in sorted order and finite step sizes.
    order = np.argsort(ratios, kind="stable")
    prefix = np.cumsum((ratios[:, None]*grad)[order], axis=0)
    lengths = np.linalg.norm(prefix, axis=1)
    if not np.all(lengths > 0):
        return vertex
    unit = prefix / lengths[:, None]
    direction = unit[0]
    for _ in range(16):
        worst = unit[np.argmin(unit @ direction)]
        delta = worst-direction
        if worst @ direction > 0 or delta @ delta == 0:
            break
        direction = direction - (direction @ delta)/(delta @ delta)*delta
    norm = np.linalg.norm(direction)
    if norm == 0 or not np.isfinite(norm):
        return vertex
    return vertex + .04*np.sqrt(lengths2[:3].min())*(direction/norm)


def verify_geometry(old, new, cells, regions, anatomy, config, *, tags=None, protected=None):
    p = settings(config)
    a, b = analyze(old, cells, regions), analyze(new, cells, regions)
    fixed = _fixed(old, cells, regions, anatomy, a, tags, p, protected)
    if not np.array_equal(old[fixed], new[fixed]):
        raise ValueError("repair moved a locked exterior/material vertex")
    if "max_edge_fraction" in p:
        radii = tet_smoothing.edge_limits(old, cells, p)
        if np.any(np.linalg.norm(new-old, axis=1) > radii*(1+1e-12)):
            raise ValueError("repair exceeded displacement limit")
    objective = p.get("objective", "mean_ratio")
    if objective != "mean_ratio":
        prior, updated = (tet_smoothing.shape(x, cells, objective, p.get("wcn")) for x in (old, new))
    if np.any(b.volumes < p["min_relative_volume"] * a.volumes):
        raise ValueError("repair cell volume below relative floor")
    # Lower-tail cumulative dominance on each accepted move preserves sums
    # of worst-k qualities, not each individual cell's quality.
    groups = [regions] if anatomy is None else [regions, anatomy]
    angle_mode = "angle_target_deg" in p
    if angle_mode:
        from .tet_angles import angle_margin
        old_angle, new_angle = angle_margin(old, cells), angle_margin(new, cells)
    for labels in groups:
        for tag in np.unique(labels):
            mask = labels == tag
            if not _dominates(b.mean_ratio[mask], a.mean_ratio[mask]):
                raise ValueError("repair degraded a material quality distribution")
            if objective != "mean_ratio" and not _dominates(updated[mask], prior[mask]):
                raise ValueError("repair degraded material shape score")
            if objective == "wcn":
                old_energy = tet_smoothing.wcn_energy(prior[mask], p["wcn"])
                if tet_smoothing.wcn_energy(updated[mask], p["wcn"]) > old_energy*(1+1e-12):
                    raise ValueError("repair increased WCN power mean")
            if angle_mode and not _dominates(new_angle[mask], old_angle[mask], tolerance=1e-10):
                raise ValueError("repair degraded material angular quality")
            if abs(b.volumes[mask].sum() / a.volumes[mask].sum() - 1) > 2e-10:
                raise ValueError("repair changed material volume")
    return a, b, fixed


def relocate(points, cells, regions, anatomy, config, *, backend="python", tags=None, protected=None):
    p = settings(config)
    base = np.asarray(points, dtype=float)
    cells = np.asarray(cells)
    points = base.copy()
    initial = analyze(base, cells, regions)
    fixed = _fixed(base, cells, np.asarray(regions), anatomy, initial, tags, p, protected)
    if backend == "native":
        if any(k in p for k in tet_smoothing.OPTIONS):
            raise ValueError("extended repair options require the Python backend")
        from ._native import core
        candidate, visited, accepted, passes = core().optimize(
            base, cells, np.asarray(regions), fixed, p["target"], p["passes"],
            p["max_moves"], p["min_relative_volume"], p.get("angle_target_deg", 0.))
        return _verified(base, candidate, cells, regions, anatomy, p, visited, accepted, passes, tags, protected)
    if backend != "python":
        raise ValueError("unknown repair backend")
    volumes, ratios = initial.volumes.copy(), initial.mean_ratio.copy()
    objective = p.get("objective", "mean_ratio")
    alternate = objective != "mean_ratio"
    scores = tet_smoothing.shape(points, cells, objective, p.get("wcn")) if alternate else ratios
    methods = p.get("methods")
    if methods is None:
        methods = ["wcn", "laplacian"] if objective == "wcn" else ["laplacian", "quality_weighted"]
        if "regions" in p or "boundaries" in p:
            methods.append("gradient")
    if "max_edge_fraction" in p:
        radii = tet_smoothing.edge_limits(base, cells, p)
    angle_target = p.get("angle_target_deg")
    if angle_target is not None:
        from .tet_angles import angle_margin
        angles = angle_margin(base, cells)
    else:
        angles = None
    free = np.ones(len(points), dtype=bool)
    free[fixed] = False
    # One CSR-like vertex-to-cell incidence; no repeated full mesh scans.
    flat = cells.ravel()
    order = np.argsort(flat, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(flat, minlength=len(points)))]
    accepted, visited, passes = 0, 0, 0
    for _ in range(p["passes"]):
        poor = scores < p["target"]
        if angles is not None:
            poor |= angles < angle_target
        bad = np.flatnonzero(poor)
        if not len(bad) or visited >= p["max_moves"]:
            break
        candidates = np.unique(cells[bad])
        candidates = candidates[free[candidates]]
        if not len(candidates):
            break
        priority = np.full(len(points), np.inf)
        severity = scores[bad]
        if angles is not None:
            severity = np.minimum(severity/p["target"], angles[bad]/angle_target)
        np.minimum.at(priority, cells[bad].ravel(), np.repeat(severity, 4))
        candidates = candidates[np.lexsort((candidates, priority[candidates]))]
        changed = 0
        passes += 1
        for node in candidates:
            if visited >= p["max_moves"]:
                break
            visited += 1
            star = order[offsets[node]:offsets[node + 1]] // 4
            local_cells = cells[star]
            if scores[star].min() >= p["target"] and (angles is None or angles[star].min() >= angle_target):
                continue
            # Compact star geometry avoids copying the full point array per trial.
            ids, local = np.unique(local_cells.ravel(), return_inverse=True)
            local = local.reshape(-1, 4)
            xyz = points[ids].copy()
            idx = int(np.searchsorted(ids, node))
            old = xyz[idx].copy()
            neighbors = xyz[np.arange(len(ids)) != idx]
            other = local[local != idx].reshape(-1, 3)
            def potential():
                return tet_smoothing.equipotential(points, cells, free, order, offsets, node, ids)

            targets = tet_smoothing.candidates(methods, old, neighbors, xyz[other],
                                               volumes[star], ratios[star], _quality_target, p, potential)
            baseline = np.sort(ratios[star])
            angular = None if angles is None else np.sort(angles[star])
            def score_for(q, m):
                if objective == "wcn":
                    return (1/tet_smoothing.wcn_energy(q, p["wcn"]), float(q.min()))
                if m is None:
                    return (float(q.min()), float(q.mean()))
                # Prioritize whichever normalized quality target is least met.
                return (min(float(q.min())/p["target"], float(m.min())/angle_target),
                        float(m.min()), float(q.min()), float(q.mean()))
            score = score_for(scores[star] if alternate else baseline, angular)
            best, best_v, best_q, best_m = None, None, None, None
            for target in targets:
                if not np.isfinite(target).all():
                    continue
                if "max_edge_fraction" in p:
                    delta = target-base[node]
                    length = np.linalg.norm(delta)
                    if length > radii[node]:
                        target = base[node] + delta*(radii[node]/length)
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
                    m = None
                    if angles is not None:
                        try:
                            m = angle_margin(xyz, local)
                        except ValueError:
                            continue
                        if not _dominates(m, angular, tolerance=1e-12):
                            continue
                    trial = ranked
                    if alternate:
                        trial = tet_smoothing.shape(xyz, local, objective, p.get("wcn"))
                        if not _dominates(trial, scores[star], tolerance=1e-14):
                            continue
                    candidate_score = score_for(trial, m)
                    if candidate_score[0] > score[0] + 1e-12:
                        best, best_v, best_q, best_m = xyz[idx].copy(), v, q, m
                        score = candidate_score
                        best_score = trial
            if best is not None:
                points[node], volumes[star], ratios[star] = best, best_v, best_q
                if alternate:
                    scores[star] = best_score
                if angles is not None:
                    angles[star] = best_m
                accepted += 1
                changed += 1
        if not changed:
            break
    return _verified(base, points, cells, regions, anatomy, p, visited, accepted, passes, tags, protected)


def _verified(base, points, cells, regions, anatomy, p, visited, accepted, passes, tags, protected):
    a, b, fixed = verify_geometry(base, points, cells, regions, anatomy, p, tags=tags, protected=protected)
    return points, b, {"format": 1, "settings": p, "attempted_moves": visited,
                       "accepted_moves": accepted, "passes_executed": passes,
                       "locked_nodes": len(fixed),
                       "moved_nodes": int(np.count_nonzero(np.any(points != base, axis=1))),
                       "before": a.report, "after": b.report,
                       **tet_smoothing.evidence(base, points, cells, p)}


def _partitions(anatomy, layer):
    # Direct tube layer IDs include zero and negative values. Map them to
    # positive subregion labels so the same interface locks apply to every cut.
    return anatomy if layer is None else layer - layer.min() + 1


def write(directory, points, cells, regions, anatomy, tags, a, config, *, layer=None, protected=None):
    from .adapt_guard import snapshot
    from .bundle_io import _write_json

    snapshot(directory / BEFORE, (points, cells, regions, a, tags), anatomy=anatomy)
    candidate, result, receipt = relocate(points, cells, regions, _partitions(anatomy, layer),
                                           config, tags=tags, protected=protected)
    _write_json(directory / REPORT, receipt)
    return candidate, result


def verify(directory, points, cells, regions, anatomy, tags, config, *, layer=None, protected=None):
    from .adapt_guard import read_snapshot
    from .bundle_io import _consistent, _read
    from .schema import load_json

    old, old_cells, old_regions, _, old_tags = read_snapshot(directory / BEFORE)
    if not (np.array_equal(cells, old_cells) and np.array_equal(regions, old_regions)
            and np.array_equal(tags, old_tags)):
        raise ValueError("repair changed topology or physical labels")
    snapshot_mesh = _read(directory / BEFORE)
    recorded_anatomy = snapshot_mesh.cell_data.get("AnatomyID")
    if ((anatomy is None) != (recorded_anatomy is None) or
            (anatomy is not None and not np.array_equal(recorded_anatomy[1], anatomy))):
        raise ValueError("repair changed anatomy labels")
    a, b, fixed = verify_geometry(old, points, cells, regions, _partitions(anatomy, layer),
                                  config, tags=tags, protected=protected)
    receipt = load_json(directory / REPORT)
    p = settings(config)
    expected = tet_smoothing.evidence(old, points, cells, p)
    if not _consistent(receipt.get("shape_score"), expected.get("shape_score")):
        raise ValueError("repair shape score mismatch")
    if not _consistent(receipt.get("wcn"), expected.get("wcn")):
        raise ValueError("repair WCN evidence mismatch")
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
    return old
