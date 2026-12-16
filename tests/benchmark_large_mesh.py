"""Opt-in Linux memory/time benchmark on deterministic cube Tet4 grids."""
import argparse
import itertools
import json
import os
import platform
import time

import numpy as np

from eonmesh.quality import analyze
from eonmesh.domains import split
from eonmesh.topology import audit_domains
from eonmesh.partition import _layout


def grid(n):
    dims = (n + 1,) * 3
    points = np.indices(dims).reshape(3, -1).T.astype(float) / n
    origins = np.indices((n,) * 3).reshape(3, -1).T
    # The production topology routines accept int32 connectivity; benchmark
    # this explicit storage choice on both old and new implementations.
    cells = np.empty((6, len(origins), 4), dtype=np.int32)
    for k, perm in enumerate(itertools.permutations(range(3))):
        corners = np.vstack(([0, 0, 0], np.cumsum(np.eye(3, dtype=int)[list(perm)], axis=0)))
        tet = np.ravel_multi_index((origins[:, None, :] + corners).transpose(2, 0, 1), dims)
        if np.linalg.det(corners[1:]) < 0:
            tet = tet[:, [1, 0, 2, 3]]
        cells[k] = tet
    return points, cells.reshape(-1, 4)


def benchmark(n, parts):
    import resource
    if not 2 <= n <= 120:
        raise ValueError("grid n must be in [2,120]")
    times = {}
    begin = time.perf_counter()
    p, t = grid(n)
    regions = np.full(len(t), 10, dtype=np.int32)
    times["generate_seconds"] = time.perf_counter() - begin
    begin = time.perf_counter()
    a = analyze(p, t, regions)
    times["analyze_seconds"] = time.perf_counter() - begin
    assert len(t) == 6*n**3
    assert a.report["exterior_faces"] == 12*n*n
    assert np.isclose(a.volumes.sum(), 1, rtol=1e-12)
    assert np.all(a.volumes > 0)
    begin = time.perf_counter()
    tags = np.full(len(a.faces), 3, dtype=np.int64)
    topology = audit_domains(split(p, t, regions, a, tags))
    assert topology["strict_pass"], topology
    times["topology_seconds"] = time.perf_counter() - begin
    begin = time.perf_counter()
    layout = _layout((p, t, regions, a, tags, None), parts)
    counts = np.bincount(layout[0], minlength=parts)
    assert counts.sum() == len(t) and counts.max()-counts.min() <= 1
    assert layout[1].max() < parts
    times["partition_layout_seconds"] = time.perf_counter() - begin
    # Linux ru_maxrss is KiB, measured in an independent process for each size.
    return {"grid": n, "cells": len(t), "points": len(p), "parts": parts,
            "connectivity_dtype": str(t.dtype),
            "cut_faces": layout[2], "ghost_requests": len(layout[5]),
            "max_rank_cells": int(counts.max()), "min_rank_cells": int(counts.min()),
            "min_mean_ratio": float(a.mean_ratio.min()), **times,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "logical_cpus": os.cpu_count()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, required=True)
    parser.add_argument("--parts", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.grid, args.parts), indent=2, allow_nan=False))
