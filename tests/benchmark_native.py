"""Run from project root, e.g. python -m tests.benchmark_native --grid 56."""
import argparse
import json
from time import perf_counter
import numpy as np
from eonmesh.quality import analyze
from tests.benchmark_large_mesh import grid


def run(n):
    p, t = grid(n)
    r = np.ones(len(t), dtype=np.int32)
    times = {}
    outputs = []
    for backend in ("python", "native"):
        start = perf_counter()
        result = analyze(p, t, r, backend=backend)
        times[backend] = perf_counter()-start
        outputs.append(result)
    a, b = outputs
    for name in ("faces", "owners", "neighbors"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    for name in ("volumes", "mean_ratio"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-12)
    return dict(cells=len(t), analyze_seconds=times)


def tube(n):
    from eonmesh.surface_projection import TriangleProjector, sampled_error
    z, a = np.mgrid[0:n//2+1, 0:n]
    angle = a.ravel()*2*np.pi/n
    p = np.column_stack([.005*np.cos(angle), .005*np.sin(angle), .03*z.ravel()/(n//2)])
    i = np.arange(n*(n//2))
    j = np.where(i % n == n-1, i-n+1, i+1)
    f = np.vstack([np.column_stack([i, j, j+n]), np.column_stack([i, j+n, i+n])])
    times = {}
    for backend in ("python", "native"):
        proj = TriangleProjector(p, f, backend=backend)
        start = perf_counter()
        out = sampled_error(p, f, proj)
        times[backend] = perf_counter()-start
        assert out["max_m"] < 1e-14
    return dict(faces=len(f), samples=out["samples"], sampled_seconds=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, default=20)
    parser.add_argument("--tube", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps({**run(args.grid), **tube(args.tube)}))
