"""Reproduce the changing straight tube layer pairs and time only map assembly."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import ConvexHull

from eonmesh import conservative_remap, layer_insertion, p1_projection
from eonmesh.bundle import build
from eonmesh.partition import _load
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def stack(base, target, core, thickness, layers):
    settings = load_json(EXAMPLES / "insert-layers.json")
    settings["boundary_layer"].update(thickness=thickness, layers=layers)
    layer_insertion.export(base, settings, target)
    points, cells, regions = _load(target)[:3]
    ids, idx = np.unique(cells[core:], return_inverse=True)
    return points[ids], idx.reshape(-1, 4), regions[core:]


def fixtures(root):
    base = root / "tube"
    build(EXAMPLES / "regrid-tube.json", base)
    core = len(_load(base)[1])
    for thickness, old, new in ((0.00015, 3, 4), (0.0001, 4, 3)):
        a = stack(base, root / f"{thickness}-{old}", core, thickness, old)
        b = stack(base, root / f"{thickness}-{new}", core, thickness, new)
        yield (*a, *b)


def digest(mapping):
    record = hashlib.sha256()
    for key, field in sorted(vars(mapping).items()):
        a = np.ascontiguousarray(field)
        record.update(repr((key, a.dtype.str, a.shape)).encode("ascii"))
        record.update(a.tobytes())
    return record.hexdigest()


def benchmark(pairs, repeat):
    jobs = {
        "split_p0": (conservative_remap.build_map, pairs[0]),
        "merge_p0": (conservative_remap.build_map, pairs[1]),
        "split_p1": (p1_projection.build_projection, pairs[0]),
    }
    hashes, groups = {}, {}
    # Initialize the optional SciPy spatial extension outside all timings.
    ConvexHull(np.vstack([np.eye(3), np.zeros(3)]))
    for _ in range(repeat):
        for name, (assemble, args) in jobs.items():
            start = perf_counter()
            result = assemble(*args)
            elapsed = perf_counter() - start
            sha = digest(result)
            if hashes.setdefault(name, sha) != sha:
                raise ValueError(f"{name} changed between repetitions")
            row = groups.setdefault(
                name,
                dict(
                    source_cells=len(args[1]),
                    target_cells=len(args[4]),
                    candidates=result.candidate_pairs,
                    intersections=len(result.blocks if name.endswith("p1") else result.volumes),
                    array_sha256=sha,
                    seconds=[],
                ),
            )
            row["seconds"].append(elapsed)
    for row in groups.values():
        row["median_s"] = median(row["seconds"])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error("repeat must be positive")
    with TemporaryDirectory() as tmp:
        pairs = list(fixtures(Path(tmp)))
        results = benchmark(pairs, options.repeat)
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                results=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
