"""Time the complete SPR stage on an existing bundle, excluding I/O and initial field setup."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import meshio
import numpy as np

from eonmesh import spr, spr_metric
from eonmesh.config import SCALES, load_json
from eonmesh.quality import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--backend", choices=("python", "native"), default="python")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    cfg = load_json(args.bundle / "recipe.json")
    opts = dict(cfg["spr"])
    if args.backend == "native":
        opts["backend"] = "native"
    else:
        opts.pop("backend", None)
    mesh = meshio.read(args.bundle / "spr_before.vtu")
    x, t = mesh.points, mesh.cells[0].data
    regions = mesh.cell_data["RegionID"][0]
    layer = mesh.cell_data.get("LayerID", [None])[0]
    a = analyze(x, t, regions)
    field = spr_metric.tensors(x, a, spr.settings(opts), SCALES[cfg["units"]])
    timings = []
    for _ in range(args.repeat):
        start = perf_counter()
        y, u, history = spr.improve(x, t, regions, a, layer, field, opts)
        timings.append(perf_counter() - start)
    b = analyze(y, u, regions)
    skip, fixed = spr.locks(t, regions, a, layer, spr.settings(opts), len(x))
    np.testing.assert_array_equal(x[fixed], y[fixed])
    np.testing.assert_array_equal(t[skip], u[skip])
    np.testing.assert_array_equal(np.sort(a.faces, axis=1), np.sort(b.faces, axis=1))
    if args.output:
        np.savez(args.output, points=y, cells=u)
    print(
        json.dumps(
            dict(
                backend=args.backend,
                tetrahedra=len(t),
                seconds=timings,
                median_seconds=float(np.median(timings)),
                history=history,
                min_mean_ratio=float(b.mean_ratio.min()),
                mean_ratio=float(b.mean_ratio.mean()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
