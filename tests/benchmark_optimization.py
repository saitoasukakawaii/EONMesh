"""Compare optimization kernels on the exact same SPR and column snapshots."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import meshio
import numpy as np

from eonmesh import cad_layers, cad_patches, layer_opt, layer_opt_audit, spr, spr_metric
from eonmesh.quality import analyze
from eonmesh.schema import SCALES, load_json


def compare(run, repeat):
    samples = {"python": [], "native": []}
    max_error = 0.0
    for i in range(repeat):
        pair = {}
        for backend in list(samples)[:: -1 if i % 2 else 1]:
            start = perf_counter()
            result = run(backend)
            samples[backend].append(perf_counter() - start)
            pair[backend] = result
        ref, out = pair["python"], pair["native"]
        np.testing.assert_array_equal(ref[1], out[1])
        if len(out) == 4:
            np.testing.assert_array_equal(ref[2], out[2])
        np.testing.assert_allclose(ref[0], out[0], atol=1e-13, rtol=0)
        max_error = max(max_error, float(np.max(np.abs(ref[0] - out[0]))))
    medians = {k: float(np.median(v)) for k, v in samples.items()}
    return dict(
        seconds=samples,
        median=medians,
        speedup=medians["python"] / medians["native"],
        max_coordinate_error_m=max_error,
        history=out[-1],
    ), out


def benchmark(folder, repeat):
    cfg = load_json(folder / "recipe.json")
    scale = SCALES[cfg["units"]]
    mesh = meshio.read(folder / "spr_before.vtu")
    x, t = mesh.points, mesh.cells[0].data
    r, layer = (mesh.cell_data[k][0] for k in ("RegionID", "LayerID"))
    a = analyze(x, t, r)
    p = spr.settings(cfg["spr"])
    field = spr_metric.tensors(x, a, p, scale)

    def smooth(backend):
        return spr.improve(
            x, t, r, a, layer, field, dict(p, backend=backend, reconnect=False, smooth=True)
        )

    results = {}
    results["smooth"], (y, u, _) = compare(smooth, repeat)
    _, fixed = spr.locks(t, r, a, layer, p, len(x))
    np.testing.assert_array_equal(x[fixed], y[fixed])
    np.testing.assert_array_equal(t, u)
    results["smooth"]["min_mean_ratio"] = float(analyze(y, u, r).mean_ratio.min())

    v = meshio.read(folder / "layer_before.vtu")
    s = meshio.read(folder / "boundaries.vtu")
    for name, values in (("RegionID", r), ("LayerID", layer)):
        np.testing.assert_array_equal(v.cell_data[name][0], values)
    x, t = v.points, v.cells[0].data
    a = analyze(x, t, r)
    tags = s.cell_data["BoundaryID"][0]
    fields = cad_patches.read_fields(cfg["geometry"], v, s)
    _, plan = cad_layers.audit_layout(cfg["geometry"], scale, x, t, r, layer, a, tags, fields)
    opts = layer_opt.settings(cfg)
    c = layer_opt.columns(x, t, layer, a, plan, opts)
    old = spr_metric.quality(x, t, field)

    def columns(backend, options):
        return layer_opt.improve(
            x, t, layer, a, field, c, dict(options, backend=backend), regions=r
        )

    for name, options in (
        ("tangent", dict(opts, reconnect=False)),
        ("reorder", dict(opts, max_tilt_deg=0)),
        ("combined", opts),
    ):
        stats, (y, u, order, _) = compare(lambda b, opt=options: columns(b, opt), repeat)
        b = analyze(y, u, r)
        new = spr_metric.quality(y, u, field)
        report = layer_opt_audit._check(
            (x, t, a, old), (y, u, b, new), r, layer, c, options, order, tags, fields
        )
        stats["passes_global_gate"] = layer_opt_audit._safe(report["before"], report["after"])
        stats["near_wall"] = report["after"]["near_wall"]
        results[name] = stats
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="CAD bundle with both SPR and layer_opt enabled")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    print(json.dumps(benchmark(args.bundle, args.repeat), indent=2))
