"""Gmsh 5 parallel Delaunay fill of an existing, locked triangular shell."""

import numpy as np

from . import cad
from .schema import FLUID, WALL, number


def _locked_faces(points, faces, xyz, boundary):
    """Recover the input triangle order after a possible Gmsh node permutation."""
    if len(boundary) != len(faces):
        raise ValueError("Gmsh changed the constrained surface triangle count")
    if not np.array_equal(xyz[: len(points)], points):
        # Match only shell nodes and demand exact coordinates. A nearby interior
        # node must never stand in for a missing or displaced surface vertex.
        nodes = {i for triangle in boundary for i in triangle}
        lookup = {tuple(xyz[i]): i for i in nodes}
        if len(lookup) != len(nodes) or len(nodes) != len(points):
            raise ValueError("Gmsh changed the constrained surface vertices")
        try:
            mapping = np.array([lookup[tuple(p)] for p in points])
        except KeyError as exc:
            raise ValueError("Gmsh moved a constrained surface vertex") from exc
        faces = mapping[faces]
    # cad._extract returns an owned dictionary keyed by sorted vertex triples.
    # Consume each entry exactly once before restoring the original face labels.
    for triangle in np.sort(faces, axis=1):
        if boundary.pop(tuple(triangle), None) is None:
            raise ValueError("Gmsh changed a constrained surface triangle")
    return faces


def mesh_plc(points, faces, tags, config):
    """Fill one closed surface in recipe units without remeshing its facets."""
    size = number(config["size"], "size")
    options = {
        **cad.meshing_options(dict(config, algorithm="pdel3d")),
        "Mesh.MeshSizeMin": size,
        "Mesh.MeshSizeMax": size,
        "Mesh.MeshSizeFactor": 1,
        "Mesh.MeshSizeFromPoints": 0,
        "Mesh.MeshSizeFromCurvature": 0,
        "Mesh.MeshSizeExtendFromBoundary": 0,
        "Mesh.ElementOrder": 1,
        "Mesh.RecombineAll": 0,
        "Mesh.MeshOnlyEmpty": 1,
        "Mesh.Renumber": 0,
        "Mesh.Optimize": 1,
        "Mesh.OptimizeNetgen": 0,
    }
    with cad._session(options) as model:
        shell = model.addDiscreteEntity(2)
        model.mesh.addNodes(2, shell, np.arange(1, len(points) + 1), points.ravel())
        model.mesh.addElementsByType(shell, 2, [], (faces + 1).ravel())
        loop = model.geo.addSurfaceLoop([shell])
        volume = model.geo.addVolume([loop])
        model.geo.synchronize()
        model.mesh.generate(3)
        # A single discrete entity keeps cap rims shared. Its temporary label
        # is replaced by the original per-triangle tags after checking the shell.
        xyz, tets, _, boundary = cad._extract(model.mesh, {volume: FLUID}, {shell: WALL}, 1.0)
    return xyz, tets, _locked_faces(points, faces, xyz, boundary), tags
