"""Netgen volume meshing on an oriented, tagged, piecewise linear surface."""

import numpy as np

from .schema import number


def _subdivide(points, faces, tags, size):
    """Bisect long edges with identical midpoint IDs on adjacent facets."""
    xyz = list(points)
    for _ in range(32):
        edges = {}
        refined, patches = [], []
        for (a, b, c), tag in zip(faces.tolist(), tags):
            tri = [(a, b, c)]
            sides = [(a, b), (b, c), (c, a)]
            order = sorted(sides, key=lambda e: np.linalg.norm(xyz[e[0]] - xyz[e[1]]), reverse=True)
            for u, v in order:
                if np.linalg.norm(xyz[u] - xyz[v]) <= size * (1 + 1.0e-12):
                    continue
                key = min(u, v), max(u, v)
                if key not in edges:
                    edges[key] = len(xyz)
                    xyz.append((xyz[u] + xyz[v]) / 2)
                mid = edges[key]
                for i, children in enumerate(tri):
                    if u in children and v in children:
                        w = next(k for k in children if k not in (u, v))
                        tri[i] = (u, mid, w)
                        tri.append((mid, v, w))
                        break
            if len(tri) == 4:
                ab, bc, ca = [edges[min(u, v), max(u, v)] for u, v in sides]
                tri = [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
            refined.extend(tri)
            patches.extend([tag] * len(tri))
        if not edges:
            return np.array(xyz), faces, tags
        faces, tags = np.asarray(refined), np.asarray(patches)
    raise ValueError("Netgen surface sizing did not converge")


def mesh_plc(points, faces, tags, config):
    """Return Netgen's Tet4 and Tri3 connectivity using EONMesh conventions."""
    try:
        from netgen.meshing import Element2D, FaceDescriptor, Mesh, MeshPoint, Pnt
    except (OSError, ImportError) as exc:
        raise ValueError("install eonmesh[netgen] to use the Netgen backend") from exc
    size = number(config["size"], "size")
    points, faces, tags = _subdivide(points, faces, tags, size)
    mesh = Mesh(dim=3)
    ids = [mesh.Add(MeshPoint(Pnt(*p))) for p in points]
    by_label = {
        tag: mesh.Add(FaceDescriptor(surfnr=i, domin=1, domout=0, bc=i))
        for i, tag in enumerate(np.unique(tags), 1)
    }
    labels = {key: tag for tag, key in by_label.items()}
    for tri, tag in zip(faces, tags):
        mesh.Add(Element2D(by_label[tag], [ids[i] for i in tri]))
    mesh.GenerateVolumeMesh(maxh=size)
    xyz = np.array([v.p for v in mesh.Points()])
    # Netgen's native reference tetrahedron uses the opposite orientation.
    # Convert the convention once, without "repairing" individual inverted cells.
    tets = np.array([[v.nr - 1 for v in el.vertices] for el in mesh.Elements3D()])
    if tets.ndim != 2 or tets.shape[1] != 4:
        raise ValueError("Netgen did not return a Tet4 volume")
    triangles, markers = [], []
    for el in mesh.Elements2D():
        triangles.append([v.nr - 1 for v in el.vertices])
        markers.append(labels[el.index])
    return xyz, tets[:, [1, 0, 2, 3]], np.array(triangles), np.array(markers)
