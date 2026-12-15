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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, default=20)
    print(json.dumps(run(parser.parse_args().grid)))
