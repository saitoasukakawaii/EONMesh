"""Opt-in end-to-end MPI mesh optimization benchmark (not a FSI benchmark)."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from . import pdeopt
from .bundle import _hash, check
from .partition import _load


def _digest(points):
    return hashlib.sha256(memoryview(
        np.ascontiguousarray(points, dtype="<f8")).cast("B")).hexdigest()


def _work(receipt):
    return {name: {key: domain[key] for key in (
        "status", "accepted_steps", "rejected_steps",
        "linear_iterations", "nonlinear_iterations")}
        for name, domain in sorted(receipt["domains"].items())}


def _coordinate_envelope(lower, upper, candidate, scale):
    """Update coordinate extrema; the L-infinity pairwise spread is exact."""
    np.minimum(lower, candidate, out=lower)
    np.maximum(upper, candidate, out=upper)
    return float(np.max(upper - lower) / scale)


def _summarize(rows, ranks, repeats, tolerance, *, pairwise_spread):
    if Counter(row["ranks"] for row in rows) != Counter({rank: repeats for rank in ranks}):
        raise ValueError("incomplete or unexpected rank samples")
    if not math.isfinite(pairwise_spread) or pairwise_spread < 0:
        raise ValueError("invalid pairwise coordinate spread")
    for row in rows:
        for field in ("relative_motion", "relative_difference"):
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError("invalid coordinate diagnostic")
    reasons = set()
    if len(ranks) < 2:
        reasons.add("no_parallel_comparison")
    if repeats < 2:
        reasons.add("fewer_than_two_samples")
    if any(row["relative_motion"] <= tolerance for row in rows):
        reasons.add("no_resolved_mesh_motion")
    if pairwise_spread > tolerance or any(
            row["relative_difference"] > tolerance for row in rows):
        reasons.add("different_coordinates")
    if any(domain["status"] == "quality_stalled"
           for row in rows for domain in row["work"].values()):
        reasons.add("quality_stalled")
    if any(row["work"] != rows[0]["work"] for row in rows):
        reasons.add("different_work_counters_or_status")
    if len({row["receipt"]["backend_sha256"] for row in rows}) != 1:
        reasons.add("different_backend_identity")
    if any(not math.isfinite(row["seconds"]) or row["seconds"] <= 0 for row in rows):
        raise ValueError("invalid timing sample")
    medians = {str(rank): statistics.median(
        row["seconds"] for row in rows if row["ranks"] == rank)
        for rank in ranks}
    return {
        "comparable": not reasons,
        "diagnostic_reasons": sorted(reasons),
        "median_seconds": medians,
        "max_pairwise_relative_difference": pairwise_spread,
        "speedup": ({key: medians["1"]/value for key, value in medians.items()}
                    if not reasons else None),
    }


def benchmark(source, cfg, ranks, repeats, out, *, tolerance=1e-8, threshold=0., retain_coordinates=False):
    """Always restart from one verified immutable Tet4 source bundle."""
    source, out = Path(source).resolve(), Path(out).resolve()
    ranks = list(ranks)
    if (not ranks or ranks[0] != 1 or ranks != sorted(set(ranks))
            or any(type(rank) is not int or not 1 <= rank <= 64 for rank in ranks)):
        raise ValueError("ranks must be strictly increasing integers starting at 1")
    if type(repeats) is not int or not 1 <= repeats <= 10:
        raise ValueError("repeats must be an integer in [1,10]")
    if "ranks" in cfg:
        raise ValueError("set ranks using the benchmark sweep only")
    if not math.isfinite(tolerance) or tolerance <= 0 or tolerance > 1e-4:
        raise ValueError("relative coordinate tolerance must be in (0,1e-4]")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("invalid quality threshold")
    if out.exists() or source == out or source in out.parents:
        raise ValueError("output must be a new directory outside the source bundle")
    cpus = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
            else os.cpu_count())
    if cpus is not None and max(ranks) > cpus:
        raise ValueError("rank sweep exceeds visible CPU affinity")
    normalized = pdeopt.settings(dict(cfg, ranks=1))
    points, cells, regions, analysis, tags, anatomy = _load(source)
    if anatomy is not None:
        raise ValueError("benchmark does not preserve internal anatomy labels")
    identity = _hash(source/"manifest.json")
    original = points.copy()
    cells_original = cells.copy()
    regions_original = regions.copy()
    tags_original = tags.copy()
    scale = float(np.max(np.ptp(original, axis=0)))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid source coordinate extent")
    if type(retain_coordinates) is not bool:
        raise ValueError("retain_coordinates must be boolean")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pde-benchmark-", dir=out.parent) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        rows = []
        reference = None
        lower = upper = None
        pairwise_spread = 0.
        for repeat in range(repeats):
            # Alternating order reduces deterministic first/last-position bias.
            for rank in (ranks if repeat % 2 == 0 else reversed(ranks)):
                start = time.perf_counter()
                candidate, after, receipt = pdeopt.optimize(
                    points, cells, regions, analysis, tags, dict(cfg, ranks=rank), threshold)
                seconds = time.perf_counter() - start
                if (not np.array_equal(points, original)
                        or not np.array_equal(cells, cells_original)
                        or not np.array_equal(regions, regions_original)
                        or not np.array_equal(tags, tags_original)):
                    raise ValueError("optimizer mutated source geometry or topology")
                if candidate.shape != original.shape or not np.isfinite(candidate).all():
                    raise ValueError("invalid candidate coordinates")
                if receipt["settings"] != dict(normalized, ranks=rank):
                    raise ValueError("backend receipt settings mismatch")
                # Outside timed region: independently recompute acceptance.
                _, verified = pdeopt.verify_geometry(
                    original, candidate, cells, regions, normalized, threshold)
                if reference is None:
                    reference = candidate.copy()
                    lower, upper = candidate.copy(), candidate.copy()
                pairwise_spread = _coordinate_envelope(lower, upper, candidate, scale)
                motion = float(np.max(np.abs(candidate-original))/scale)
                delta = float(np.max(np.abs(candidate-reference))/scale)
                rows.append({
                    "repeat": repeat+1, "ranks": rank, "seconds": seconds,
                    "relative_motion": motion, "relative_difference": delta,
                    "coordinate_sha256": _digest(candidate),
                    "minimum_mean_ratio": float(verified.mean_ratio.min()),
                    "work": _work(receipt), "receipt": receipt,
                })
                if retain_coordinates:
                    name = f"coordinates-r{rank:02d}-s{repeat+1:02d}.npy"
                    np.save(stage/name, candidate, allow_pickle=False)
                    rows[-1]["coordinate_file"] = name
                    rows[-1]["coordinate_file_sha256"] = _hash(stage/name)
        check(source)
        if _hash(source/"manifest.json") != identity:
            raise ValueError("source bundle changed during benchmark")
        report = {
            "schema": 1, "source_manifest_sha256": identity,
            "source_coordinates_sha256": _digest(original),
            "points": len(points), "cells": len(cells), "settings": normalized,
            "rank_sweep": ranks, "repeats": repeats, "relative_tolerance": tolerance,
            "quality_threshold": threshold, "retained_coordinates": retain_coordinates,
            "timing_scope": "end_to_end_optimize_including_partition_io_and_checks",
            "host": {"platform": platform.platform(), "python": platform.python_version(),
                     "numpy": np.__version__, "visible_cpus": cpus,
                     "thread_environment": {key: os.environ.get(key) for key in
                                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                             "MKL_NUM_THREADS")}},
            "samples": rows, **_summarize(rows, ranks, repeats, tolerance,
                                          pairwise_spread=pairwise_spread),
        }
        (stage/"benchmark.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--relative-tolerance", type=float, default=1e-8)
    parser.add_argument("--min-mean-ratio", type=float, default=0.)
    parser.add_argument("--retain-coordinates", action="store_true", help="save every candidate for independent offline audit")
    args = parser.parse_args()
    cfg = json.loads(args.settings.read_text(encoding="utf8"))
    report = benchmark(args.source, cfg, args.ranks, args.repeats, args.out,
                       tolerance=args.relative_tolerance, threshold=args.min_mean_ratio,
                       retain_coordinates=args.retain_coordinates)
    print(json.dumps({key: report[key] for key in
                      ("points", "cells", "comparable", "diagnostic_reasons",
                       "median_seconds", "max_pairwise_relative_difference", "speedup")}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
