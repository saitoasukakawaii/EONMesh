"""Bounded serial search for quality-improving interior Tet4 contractions."""
from collections import Counter
from itertools import combinations

import numpy as np

from .config import number
from .edge_contraction import ContractionRejected, EdgeContraction, _boundary, contract_edge
from .quality import analyze

_EDGES = np.array(list(combinations(range(4), 2)))


def _candidates(p, t, analysis, ids, locked, target, max_length):
    poor = t[analysis.mean_ratio < target]
    if not len(poor):
        return []
    edges = np.unique(np.sort(poor[:, _EDGES].reshape(-1, 2), axis=1), axis=0)
    edges = edges[~np.any(locked[edges], axis=1)]
    if not len(edges):
        return []
    d = p[edges[:, 0]]-p[edges[:, 1]]
    lengths = np.hypot(np.hypot(d[:, 0], d[:, 1]), d[:, 2])
    good = np.isfinite(lengths) & (lengths > 0) & (lengths <= max_length)
    edges, lengths = edges[good], lengths[good]
    # Shortest physical edge first; original IDs break exact ties.
    order = np.lexsort((ids[edges[:, 1]], ids[edges[:, 0]], lengths))
    return [(int(edges[i, 0]), int(edges[i, 1]), float(lengths[i])) for i in order]


def _regional_ok(before, after):
    if before["regions"].keys() != after["regions"].keys():
        return False
    for label, old in before["regions"].items():
        new = after["regions"][label]
        if (not np.isclose(new["volume"]["sum"], old["volume"]["sum"], rtol=1e-12, atol=0)
                or any(new["mean_ratio"][k]+1e-12 < old["mean_ratio"][k]
                       for k in ("min", "p05", "mean"))):
            return False
    return True


def coarsen_edges(points, cells, regions, *, max_edge_length, tags=None,
                  protected_nodes=(), target_quality=.4, min_quality=.05,
                  max_operations=10, max_attempts=100, max_star_cells=4096):
    """Search short edges of poor cells, accepting at most one per round.

    Every directed trial passes the complete CORE-03C topology, volume and
    quality checks on the current mesh. After a success the graph, quality,
    and protected vertices are rebuilt; stale candidates are never reused.
    Length uses the same units as points. Protected IDs refer to the original
    mesh. The result maps surviving original point and cell identities only;
    changed cells do not have the same geometric support as their originals.
    This is a bounded serial reference, not an MPI or field-transfer path.
    """
    p, t, r = map(np.asarray, (points, cells, regions))
    if len(t) > 50000:
        raise ValueError("reference multiround contraction limited to 50000 cells")
    length = number(max_edge_length, "maximum contraction edge length")
    target = number(target_quality, "contraction target quality")
    floor = number(min_quality, "contraction minimum quality")
    if (not 0 < floor <= target <= 1 or type(max_operations) is not int
            or not 1 <= max_operations <= 200 or type(max_attempts) is not int
            or not 1 <= max_attempts <= 200 or type(max_star_cells) is not int
            or not 4 <= max_star_cells <= 100000):
        raise ValueError("invalid multiround contraction controls")
    initial = analyze(p, t, r)
    p, t, r = p.astype(float, copy=True), t.astype(np.intp, copy=True), r.copy()
    lock = np.asarray(protected_nodes)
    if (lock.ndim != 1 or (len(lock) and (lock.dtype.kind not in "iu"
            or lock.min() < 0 or lock.max() >= len(p) or len(np.unique(lock)) != len(lock)))):
        raise ValueError("invalid original protected nodes")
    lock = lock.astype(np.intp)
    tags = None if tags is None else np.asarray(tags)
    if tags is not None:
        if (tags.shape != (len(initial.faces),) or tags.dtype.kind not in "iu"
                or np.any(tags <= 0)):
            raise ValueError("invalid boundary tags")
        tags = tags.copy()
    point_ids = np.arange(len(p), dtype=np.intp)
    cell_ids = np.arange(len(t), dtype=np.intp)
    original_boundary = _boundary(initial, r, point_ids, tags)
    operations, failures = [], Counter()
    analysis = initial
    attempts = 0
    while True:
        if len(operations) >= max_operations:
            stop = "operation_budget"
            break
        if attempts >= max_attempts:
            stop = "attempt_budget"
            break
        caller_locked = np.flatnonzero(np.isin(point_ids, lock))
        locked = np.zeros(len(p), dtype=bool)
        locked[analysis.faces.ravel()] = True
        locked[caller_locked] = True
        edges = _candidates(p, t, analysis, point_ids, locked, target, length)
        if not edges:
            stop = "no_candidates"
            break
        accepted = False
        for u, v, edge_length in edges:
            # Try the smaller original ID as survivor first, then reverse.
            for keep, remove in ((u, v), (v, u)):
                if attempts >= max_attempts:
                    break
                attempts += 1
                try:
                    candidate = contract_edge(p, t, r, (keep, remove), tags=tags,
                                              protected_nodes=caller_locked,
                                              min_quality=floor, max_star_cells=max_star_cells)
                except ContractionRejected as exc:
                    failures[str(exc)] += 1
                    continue
                if not _regional_ok(initial.report, candidate.report["after"]):
                    failures["cumulative regional volume or quality gate failed"] += 1
                    continue
                next_points = point_ids[candidate.point_ids]
                next_cells = cell_ids[candidate.cell_ids]
                next_analysis = analyze(candidate.points, candidate.cells, candidate.regions)
                if (_boundary(next_analysis, candidate.regions, next_points, candidate.tags)
                        != original_boundary):
                    failures["cumulative original tagged boundary gate failed"] += 1
                    continue
                operations.append(dict(keep_original_node=int(point_ids[keep]),
                                       remove_original_node=int(point_ids[remove]),
                                       edge_length=edge_length,
                                       deleted_original_cells=cell_ids[candidate.report["deleted_cells"]].tolist(),
                                       changed_original_cells=cell_ids[candidate.report["changed_cells"]].tolist(),
                                       cavity_min_gain=candidate.report["cavity_min_gain"]))
                p, t, r, tags = candidate.points, candidate.cells, candidate.regions, candidate.tags
                point_ids, cell_ids, analysis = next_points, next_cells, next_analysis
                accepted = True
                break
            if accepted or attempts >= max_attempts:
                break
        if not accepted:
            stop = "attempt_budget" if attempts >= max_attempts else "no_admissible_edge"
            break

    final = analyze(p, t, r)
    if (_boundary(final, r, point_ids, tags) != original_boundary
            or not _regional_ok(initial.report, final.report)
            or not np.array_equal(p, np.asarray(points, dtype=float)[point_ids])):
        raise ContractionRejected("multiround final geometry audit failed")
    report = dict(format=1, operation="serial-interior-edge-coarsening",
                  node_id_base=0, cell_id_base=0, attempts=attempts,
                  accepted_operations=len(operations), stop_reason=stop,
                  operations=operations, rejected=dict(sorted(failures.items())),
                  settings=dict(max_edge_length=length, target_quality=target,
                                min_quality=floor, max_operations=max_operations,
                                max_attempts=max_attempts, max_star_cells=max_star_cells,
                                protected_nodes=sorted(map(int, lock))),
                  before=initial.report, after=final.report, boundary_preserved=True,
                  tags_verified=tags is not None, surviving_coordinates_unchanged=True,
                  field_transfer_verified=False, mpi_execution_verified=False)
    return EdgeContraction(p, t, r, tags, point_ids, cell_ids, report)
