"""Compare two fills of one Y-branch front. Run with python -m tests.benchmark_surface_core."""

import json
from statistics import median
from time import perf_counter

import numpy as np

from eonmesh import cad, surface, surface_layers
from eonmesh.schema import load_json
from eonmesh.viewer import EXAMPLES


def run():
    g = load_json(EXAMPLES / "vmtk-branch-fsi.json")["geometry"]
    s = surface.prepare_surface(g, EXAMPLES / g["path"])
    f = surface_layers.prepare_layers(s.points, s.faces, s.tags, g, scale=0.001)
    reference = f.inner.copy()
    cases = [dict(type="surface", backend="tetgen", max_volume=g["max_volume"]),
             dict(type="surface", backend="pdel3d", size=0.24, threads=4)]
    records = []
    for i in range(6):
        for opt in cases[::(-1 if i % 2 else 1)]:
            with cad.meshing_report(opt) as evidence:
                start = perf_counter()
                core = surface.fill_core(f.inner, f.faces, f.tags, opt)
                elapsed = perf_counter() - start
            if evidence:
                fills = evidence["fills"]
                if not fills or not all(r["parallel_exports"] and not r["serial_fallback"]
                                        and opt["threads"] in r["observed_threads"] for r in fills):
                    raise RuntimeError("parallel fill not confirmed")
            a, _, _ = surface.validate_core(reference, f.faces, f.tags, core)
            xyz, cells, faces, tags, layout = surface_layers.assemble(f, core)
            xyz0 = s.points - s.points[0]
            x, y, z = xyz0[s.faces.T]
            volume = np.einsum("ij,ij->", x, np.cross(y, z)) / 6
            surface._validate_fill(surface._areas(s.points, s.faces, s.tags), volume,
                                   xyz, cells, faces, tags)
            if not np.array_equal(reference, f.inner):
                raise RuntimeError("backend changed its input")
            records.append(dict(iteration=i, backend=opt["backend"], ms=elapsed * 1000,
                                tets=len(core[1]), wedges=len(layout["wedges"]),
                                **a.report["mean_ratio"]))
    summary = {}
    for cfg in cases:
        rows = [r for r in records if r["backend"] == cfg["backend"] and r["iteration"]]
        summary[cfg["backend"]] = {
            key: median(r[key] for r in rows) for key in ("ms", "tets", "min", "p05", "mean")
        }
    return dict(options=cases, medians=summary, runs=records)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
