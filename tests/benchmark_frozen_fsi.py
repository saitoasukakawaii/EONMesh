"""Re-fill a two-domain mesh, preserving all prescribed surfaces and fluid layers."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import gmsh
import meshio
import numpy as np

from eonmesh import cad_layers
from eonmesh.domains import interface_pairs, label_faces, split
from eonmesh.quality import analyze
from eonmesh.tet_angles import dihedral_angles


def faces(rows):
    return set(map(tuple, np.sort(rows, axis=1).tolist()))


def benchmark(root, mm, threads, parallel, count, netgen):
    volume = meshio.read(root / "volume.vtu")
    surface = meshio.read(root / "boundaries.vtu")
    p = volume.points
    t = volume.cells_dict["tetra"]
    r = volume.cell_data_dict["RegionID"]["tetra"]
    body = volume.cell_data_dict["LayerID"]["tetra"] <= 0
    initial = analyze(p, t, r)
    ids, loc = np.unique(t[body], return_inverse=True)
    base = analyze(p[ids], loc.reshape(-1, 4), r[body])
    shell = ids[base.faces]
    keep = np.unique(shell)
    mapping = np.full(len(p), -1)
    mapping[keep] = np.arange(len(keep))
    fluid = r[body][base.owners] == 10
    ext = base.neighbors < 0
    core, solid, common = (mapping[shell[mask]] for mask in (fluid & ext, ~fluid & ext, ~ext))
    layers = t[~body]
    other = np.setdiff1d(layers, keep)
    source = surface.point_data["VolumeNodeID"].ravel() - 1
    tri = source[surface.cells_dict["triangle"]]
    tags = surface.cell_data_dict["BoundaryID"]["triangle"].ravel()
    internal = surface.cell_data_dict["OtherSideID"]["triangle"].ravel() == 13
    if faces(tri[internal]) != faces(initial.faces[initial.neighbors >= 0]):
        raise ValueError("archived interface mismatch")
    if parallel and gmsh.GMSH_API_VERSION_MAJOR < 5:
        raise ValueError("pdel3d requires Gmsh 5")
    options = {"Mesh.MeshSizeMin": mm, "Mesh.MeshSizeMax": mm,
               "Mesh.MeshSizeFromPoints": 0, "Mesh.MeshSizeFromCurvature": 0,
               "Mesh.MeshSizeExtendFromBoundary": 0, "Mesh.Algorithm3D": 11 if parallel else 1,
               "General.NumThreads": threads, "Mesh.MaxNumThreads3D": threads}
    if netgen:
        options.update({"Mesh.OptimizeNetgen": 1, "Mesh.OptimizeThreshold": 0.5})
    generate = gmsh.model.mesh.generate
    log = []

    def observe(dim):
        gmsh.logger.start()
        try:
            generate(dim)
            log.extend(gmsh.logger.get())
        finally:
            gmsh.logger.stop()

    points = p[keep] * 1000
    for i in range(count + 1):
        log.clear()
        with patch.object(gmsh.model.mesh, "generate", new=observe):
            start = perf_counter()
            xyz, cells, regions = cad_layers._fill(points, core, solid, options, [], common)
            elapsed = perf_counter() - start
        if any("falling back" in s.lower() for s in log) or (
            parallel and not any("Done exporting" in s for s in log)
        ):
            raise RuntimeError("unexpected Gmsh execution path")
        mapping[other] = len(xyz) + np.arange(len(other))
        if (mapping[tri] < 0).any():
            raise ValueError("unmapped boundary")
        x = np.vstack((p[keep], xyz[len(keep):] / 1000, p[other]))
        c = np.vstack((cells, mapping[layers]))
        reg = np.r_[regions, r[~body]]
        a = analyze(x, c, reg)
        exterior = dict(zip(map(tuple, np.sort(mapping[tri[~internal]], axis=1)), tags[~internal]))
        labels = label_faces(a, exterior)
        pairs = interface_pairs(*split(x, c, reg, a, labels))
        if faces(a.faces[a.neighbors >= 0]) != faces(mapping[tri[internal]]):
            raise ValueError("FSI interface changed")
        for region in ("10", "20"):
            target = initial.report["regions"][region]["volume"]["sum"]
            if not np.isclose(a.report["regions"][region]["volume"]["sum"], target,
                              rtol=1e-10, atol=0):
                raise ValueError("domain volume changed")
        angles = dihedral_angles(x, c).min(axis=1)
        print(json.dumps(dict(
            trial=i, gmsh=gmsh.__version__, algorithm=options["Mesh.Algorithm3D"],
            threads=threads, size_mm=mm, fill_s=elapsed, tetrahedra=len(c), netgen=netgen,
            fixed_layer_cells=len(layers), interface_faces=int(internal.sum()),
            interface_nodes=len(pairs), mean_ratio=a.report["mean_ratio"],
            min_angle_deg=float(angles.min()), below_10_deg=int((angles < 10).sum()),
            evidence=[s for s in log if "Done exporting" in s or " threads" in s],
        )), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--size-mm", type=float, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--pdel3d", action="store_true")
    parser.add_argument("--netgen", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1 or not 0 < args.size_mm < float("inf"):
        parser.error("invalid benchmark settings")
    benchmark(args.bundle, args.size_mm, args.threads, args.pdel3d, args.repeats, args.netgen)
