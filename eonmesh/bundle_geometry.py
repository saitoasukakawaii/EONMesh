"""Read the exported volume, reconstruct its labelled boundary and verify solver files."""

import numpy as np

from .bundle_io import _read
from .quality import analyze


def _verify_msh(path, domain):
    with path.open("rb") as f:
        if f.readline().strip() != b"$MeshFormat" or f.readline().strip() != b"2.2 0 8":
            raise ValueError(f"{path.name}: expected Gmsh 2.2 ASCII")
    m = _read(path)
    if [b.type for b in m.cells] != ["triangle", "tetra"] or not (
        np.array_equal(m.points, domain.points)
        and np.array_equal(m.cells[0].data, domain.faces)
        and np.array_equal(m.cells[1].data, domain.cells)
    ):
        raise ValueError(f"{path.name}: coordinates or connectivity do not match VTU")
    for field in ("gmsh:physical", "gmsh:geometrical"):
        if (
            field not in m.cell_data
            or not np.array_equal(m.cell_data[field][0], domain.tags)
            or not np.all(m.cell_data[field][1] == domain.region)
        ):
            raise ValueError(f"{path.name}: incorrect {field} labels")


def _volume_boundary(directory, minimum):
    volume = _read(directory / "volume.vtu")
    surface = _read(directory / "boundaries.vtu")
    if [b.type for b in volume.cells] != ["tetra"] or [b.type for b in surface.cells] != [
        "triangle"
    ]:
        raise ValueError("expected Tet4 volume and Tri3 boundary")
    points, cells = volume.points, volume.cells[0].data
    regions = volume.cell_data["RegionID"][0]
    a = analyze(points, cells, regions, min_mean_ratio=minimum)
    surface_ids, local = np.unique(a.faces.ravel(), return_inverse=True)
    if not (
        np.array_equal(surface.point_data["VolumeNodeID"], surface_ids + 1)
        and np.array_equal(surface.points, points[surface_ids])
        and np.array_equal(surface.cells[0].data, local.reshape(-1, 3))
        and np.array_equal(surface.cell_data["OtherSideID"][0], np.where(a.neighbors >= 0, 13, 0))
        and np.array_equal(surface.cell_data["OwnerRegion"][0], regions[a.owners])
    ):
        raise ValueError("boundary VTU is inconsistent with tetrahedra")
    return volume, surface, points, cells, regions, a, surface.cell_data["BoundaryID"][0]
