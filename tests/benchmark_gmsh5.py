"""Compare Gmsh builds with identical EONMesh inputs. See docs/gmsh5.md."""

import argparse
import json
import os
import platform
import re
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import gmsh
import numpy as np
import scipy

from eonmesh import bundle
from eonmesh.config import recipe
from eonmesh.domains import interface_pairs, label_faces, split
from eonmesh.quality import analyze
from eonmesh.tet_angles import dihedral_angles

CASES = {"cad": "cad-fsi", "layered": "layered-cad-fsi", "tube": "direct-fsi"}


def run(case, algorithm, threads, cad_size):
    cfg, src, scale, threshold = recipe(Path("examples") / (CASES[case] + ".json"))
    geom = cfg["geometry"]
    # Measure the generator before optional slip/repair or file output.
    geom.pop("surface_slip", None)
    if case == "cad":
        geom.pop("refinement_balls")
        geom["size"] = cad_size
    if case == "layered":
        geom["size"] = 0.24
    geom["algorithm"] = algorithm
    if threads != 1 or algorithm == "pdel3d":
        geom["threads"] = threads
    generate = gmsh.model.mesh.generate
    log = []
    times = []

    def observe(dim):
        if dim != 3:
            return generate(dim)
        option = gmsh.option.getNumber
        wanted = {"pdel3d": 11, "delaunay": 1}[algorithm]
        if option("Mesh.Algorithm3D") != wanted or option("General.NumThreads") != threads:
            raise RuntimeError("unexpected Gmsh options")
        gmsh.logger.start()
        try:
            start = perf_counter()
            generate(dim)
            times.append(perf_counter() - start)
            log.extend(gmsh.logger.get())
        finally:
            gmsh.logger.stop()

    with patch.object(gmsh.model.mesh, "generate", new=observe):
        start = perf_counter()
        p, t, r, boundary, *fields = bundle._generate(geom, scale, src)
        elapsed = perf_counter() - start
    evidence = [line for line in log if re.search(
        r"Done exporting .* tets|Delaunay of .* threads|falling back|Done meshing 3D|^Warning",
        line, re.I
    )]
    if len(times) != 1 or any("falling back" in s.lower() for s in log):
        raise RuntimeError(f"missing, repeated or fallback fill: {evidence}")
    if algorithm == "pdel3d" and not any("Done exporting" in s for s in evidence):
        raise RuntimeError(f"parallel export absent: {evidence}")
    a = analyze(p, t, r, min_mean_ratio=threshold)
    tags = label_faces(a, boundary)
    pairs = interface_pairs(*split(p, t, r, a, tags))
    if fields:
        bundle._layer_backend(geom).audit(geom, scale, p, t, r, fields[-1], a, tags)
    angles = dihedral_angles(p, t).min(axis=1)
    return dict(
        case=case, algorithm=algorithm, threads=threads, gmsh=gmsh.__version__, size_mm=geom["size"],
        generate_s=elapsed, gmsh_call_s=times[0], tet_per_s=len(t) / elapsed,
        points=len(p), tetrahedra=len(t), interface_nodes=len(pairs),
        interface_faces=a.report["interface_faces"], volume_m3=a.report["volume"]["sum"],
        fluid_m3=a.report["regions"]["10"]["volume"]["sum"],
        mean_ratio=a.report["mean_ratio"], below_0_2=int((a.mean_ratio < 0.2).sum()),
        min_angle_deg=float(angles.min()), below_10_deg=int((angles < 10).sum()),
        evidence=evidence,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["delaunay", "pdel3d"], required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cad-size-mm", type=float, default=0.13)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if Path(bundle.__file__).resolve().parent.parent != Path.cwd().resolve():
        parser.error("run from the checkout being measured with it on PYTHONPATH")
    info = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), logical_cpus=os.cpu_count())
    with args.output.open("x", encoding="utf-8") as out:
        for case in args.cases:
            for i in range(args.repeats + 1):
                row = run(case, args.algorithm, args.threads, args.cad_size_mm)
                print(case, i, row["tetrahedra"], round(row["generate_s"], 4), flush=True)
                print(json.dumps(dict(**row, trial=i, environment=info)), file=out, flush=True)


if __name__ == "__main__":
    main()
