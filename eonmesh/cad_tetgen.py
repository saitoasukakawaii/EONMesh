"""Fill Gmsh surface meshes with TetGen, preserving every shared triangular facet."""

import numpy as np

from .quality import analyze
from .schema import FLUID, SOLID


def fill_shells(points, shells, size):
    from .surface import _tetgen

    coords, cells, labels = [points], [], []
    offset = len(points)
    for region, triangles in shells:
        ids, local = np.unique(triangles, return_inverse=True)
        local = local.reshape(-1, 3)
        x, t, _, _ = _tetgen(
            points[ids], local, np.ones(len(local), dtype=np.int32),
            {"max_volume": float(size) ** 3 / 6}, preserve_boundary=True,
        )
        if not np.array_equal(x[:len(ids)], points[ids]):
            raise ValueError("TetGen moved or reordered a prescribed CAD node")
        r = np.full(len(t), region, dtype=np.int64)
        boundary = analyze(x, t, r).faces
        if len(boundary) != len(local) or (
            set(map(tuple, np.sort(boundary, axis=1))) != set(map(tuple, np.sort(local, axis=1)))
        ):
            raise ValueError("TetGen changed a prescribed CAD facet or filled a cavity")
        extra = x[len(ids):]
        index = np.r_[ids, np.arange(offset, offset + len(extra))]
        coords.append(extra)
        cells.append(index[t])
        labels.append(r)
        offset += len(extra)
    return np.vstack(coords), np.vstack(cells), np.concatenate(labels)


def fill(points, core, solid, options, balls, common):
    if balls:
        raise ValueError("TetGen does not use Gmsh volume refinement balls")
    return fill_shells(points, [(FLUID, np.vstack([core, common])),
                                (SOLID, np.vstack([solid, common]))], options["Mesh.MeshSizeMax"])


def generate(model, regions, exterior, size, scale):
    from .cad import _topology

    mesh = model.mesh
    mesh.generate(2)
    ids, xyz, _ = mesh.getNodes(returnParametricCoord=False)
    order = np.argsort(ids)
    ids = ids[order]
    shells = {v: [] for v in regions}
    boundary = {}
    for face, parents in _topology(model)[1].items():
        types, _, rows = mesh.getElements(2, face)
        if list(types) != [2] or not len(rows[0]):
            raise ValueError("expected linear Gmsh surface triangles")
        idx = np.searchsorted(ids, rows[0])
        if np.any(idx >= len(ids)) or not np.array_equal(ids[idx], rows[0]):
            raise ValueError("unknown Gmsh surface node")
        tri = idx.reshape(-1, 3)
        for v in parents:
            shells[v].append(tri)
        if face in exterior:
            boundary.update((tuple(f), exterior[face]) for f in np.sort(tri, axis=1).tolist())
    parts = [(regions[v], np.vstack(group)) for v, group in shells.items()]
    x, t, r = fill_shells(xyz.reshape(-1, 3)[order], parts, size)
    return x * scale, t, r, boundary
