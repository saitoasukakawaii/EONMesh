"""Gmsh 2.2 ASCII mixed mesh and matching per-domain Tet4 companions."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .config import FLUID, SOLID, WALL, INTERFACE
from .mixed_transition import _cycle, audit_transition
from .pyramid_transition import _check_plane
from .quality import analyze


def _triangles(face):
    # Pull from the smallest global ID, independent of owner and winding.
    f = _cycle(face)
    yield f[:3]
    if len(f) == 4:
        yield (f[0], f[2], f[3])


def _tags(boundary):
    tags = {}
    for face, value in boundary:
        ids = np.asarray(face)
        if (ids.shape not in ((3,), (4,)) or ids.dtype.kind not in "iu"
                or not isinstance(value, (int, np.integer)) or isinstance(value, bool)
                or not 1 <= int(value) <= 2147483647):
            raise ValueError("invalid exterior face or physical ID")
        key = tuple(sorted(ids.tolist()))
        if key in tags:
            raise ValueError("duplicate exterior face")
        tags[key] = (_cycle(tuple(ids.tolist())), int(value))
    return tags


def _msh(path, points, records):
    with path.open("x", encoding="ascii", newline="\n") as out:
        out.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n")
        out.write(f"{len(points)}\n")
        for i, (x, y, z) in enumerate(points, 1):
            out.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
        out.write(f"$EndNodes\n$Elements\n{len(records)}\n")
        for i, (kind, tag, row) in enumerate(records, 1):
            nodes = " ".join(str(int(j)+1) for j in row)
            out.write(f"{i} {kind} 2 {tag} {tag} {nodes}\n")
        out.write("$EndElements\n")


def _domain(path, points, tets, region, boundary):
    ids, inverse = np.unique(tets, return_inverse=True)
    local = inverse.reshape(-1, 4)
    audit = analyze(points[ids], local, np.full(len(local), region))
    tags = {_cycle(tri): tag for tri, tag in boundary}
    surfaces = []
    for face in audit.faces:
        key = _cycle(tuple(ids[face].tolist()))
        if key not in tags:
            raise ValueError("Tet4 exterior differs from mixed boundary")
        surfaces.append((2, tags.pop(key), face))
    if tags or len(surfaces) != len(boundary):
        raise ValueError("missing or repeated Tet4 boundary triangles")
    _msh(path, points[ids], surfaces + [(4, region, row) for row in local])
    return len(local), ids


def _interface_map(domains, node_ids):
    fluid, solid = domains[FLUID], domains[SOLID]
    if {tag for _, tag in fluid} & {tag for _, tag in solid}:
        raise ValueError("FSI domains require disjoint boundary tags")
    triangles = [tri for tri, tag in fluid if tag == WALL]
    nodes = sorted({v for tri in triangles for v in tri})
    shared = np.intersect1d(node_ids[FLUID], node_ids[SOLID])
    if not nodes or not np.array_equal(shared, nodes):
        raise ValueError("shared domain nodes differ from the FSI interface")
    # All three columns are one-based IDs in the published Gmsh files.
    rows = np.column_stack((nodes, np.searchsorted(node_ids[FLUID], nodes),
                            np.searchsorted(node_ids[SOLID], nodes))) + 1
    return dict(version=1, columns=["mixed", "fluid", "solid"], nodes=rows.tolist(),
                fluid_tag=WALL, solid_tag=INTERFACE,
                mixed_triangles=(np.asarray(triangles) + 1).tolist())


def write_transition_msh(directory, points, *, regions, boundary,
                         tets=None, wedges=None, pyramids=None):
    """Write SI coordinates and tagged faces to a new output directory.

    Supply one (cyclic node sequence, physical ID) per exterior face.
    Region order is Tet4, Wedge6, Pyramid5. Internal 10/20 faces are
    derived and tagged 3 on the fluid side, 13 on the solid side.
    """
    target = Path(directory)
    if target.exists():
        raise FileExistsError(target)
    audit = audit_transition(points, tets=tets, wedges=wedges, pyramids=pyramids)
    p = np.asarray(points, dtype=float)
    r = np.asarray(regions)
    if (r.shape != audit["volumes"].shape or r.dtype.kind not in "iu"
            or not np.isin(r, [FLUID, SOLID]).all()):
        raise ValueError("expected one region 10 or 20 per mixed cell")
    r = r.astype(np.intp)
    cells = [(kind, tuple(map(int, row))) for kind, block in
             ((4, tets), (6, wedges), (7, pyramids)) if block is not None for row in block]
    if len({v for _, row in cells for v in row}) != len(p):
        raise ValueError("unused mixed mesh points")
    tags = _tags(boundary)
    domains = {int(region): [] for region in np.unique(r)}
    surface, children, parents = [], [], []
    roots = [min(row) for _, row in cells]
    for face, owner, neighbor in audit["faces"]:
        if len(face) == 4:
            _check_plane(p[list(face)])
        # Cone only faces opposite the minimum-ID vertex. Incident
        # quadrilaterals inherit exactly the same minimum-ID diagonal.
        for index, outward in ((owner, face), (neighbor, face[::-1])):
            if index >= 0 and roots[index] not in face:
                for tri in _triangles(outward):
                    children.append((roots[index], *tri))
                    parents.append(index)
        region = r[owner]
        if neighbor < 0:
            entry = tags.pop(tuple(sorted(face)), None)
            if entry is None or entry[0] not in (_cycle(face), _cycle(face[::-1])):
                raise ValueError("missing exterior label or invalid face cycle")
            tag = entry[1]
            if len(domains) == 2 and tag == (WALL if region == FLUID else INTERFACE):
                raise ValueError("exterior label conflicts with FSI interface")
            domains[region].extend((tri, tag) for tri in _triangles(face))
        elif region != r[neighbor]:
            if region != FLUID:
                face = face[::-1]
            tag = WALL
            for tri in _triangles(face):
                domains[FLUID].append((tri, WALL))
                domains[SOLID].append((tri[::-1], INTERFACE))
        else:
            continue
        surface.append((len(face)-1, tag, face))
    if tags:
        raise ValueError("unexpected exterior labels")
    children = np.asarray(children, dtype=np.intp)
    child_regions = r[parents]
    check = analyze(p, children, child_regions)
    volumes = np.bincount(parents, weights=check.volumes, minlength=len(cells))
    if not np.allclose(volumes, audit["volumes"], rtol=1e-10, atol=0):
        raise ValueError("Tet4 subdivision changed parent volume")
    counts, node_ids = {}, {}
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "mesh"
        stage.mkdir()
        records = sorted(surface, key=lambda item: item[0])
        records.extend((kind, int(tag), row) for (kind, row), tag in zip(cells, r))
        _msh(stage / "mixed.msh", p, records)
        for region, faces in domains.items():
            name = "fluid.msh" if region == FLUID else "solid.msh"
            counts[name], node_ids[region] = _domain(
                stage / name, p, children[child_regions == region], region, faces)
        if len(domains) == 2:
            mapping = _interface_map(domains, node_ids)
            (stage / "interface.json").write_text(json.dumps(mapping) + "\n", encoding="utf8")
        stage.rename(target)
    return counts
