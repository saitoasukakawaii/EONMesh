"""Read-only face-connected volume and edge-connected boundary topology audit."""

from pathlib import Path

import numpy as np

from .connectivity import TRI_EDGES, components, incidence
from .schema import FLUID, SOLID, WALL, load_json


def _component_sizes(n, owners, paired):
    """Union only elements sharing a complete face/edge, not just a vertex."""
    labels = components(n, owners[:-1][paired], owners[1:][paired])
    return np.sort(np.bincount(labels))[::-1].tolist()


def _surface(faces, *, closed_nodes=None):
    raw, order, paired, starts, counts = incidence(faces, TRI_EDGES)
    sizes = _component_sizes(len(faces), order // 3, paired)
    two = starts[counts == 2]
    direction = raw[order, 0] < raw[order, 1]
    report = {
        "triangles": len(faces),
        "components": len(sizes),
        "component_sizes": sizes,
        "open_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "orientation_conflicts": int(np.count_nonzero(direction[two] == direction[two + 1])),
    }
    if closed_nodes is not None and np.all(counts == 2) and not report["orientation_conflicts"]:
        report["pinched_vertices"] = _pinches(faces, closed_nodes, edges=(raw, order))
    return report


def declared_components(geometry):
    """Use only a declared flow topology, never a count inferred from a failed mesh."""
    count = geometry.get("fluid_components", 1)
    if type(count) is not int or count not in (1, 2):
        raise ValueError("expected one or two fluid components")
    if count == 2 and geometry.get("type") != "tet_mesh":
        raise ValueError("two lumens require an explicit tet_mesh")
    return count


def source_components(source):
    """Read the topology contract of a verified input package."""
    return declared_components(load_json(Path(source) / "recipe.json")["geometry"])


def _pinches(faces, n, *, edges=None):
    """Count vertices with disconnected incident fans on an oriented closed surface.

    Each outgoing half-edge has one successor about its start vertex: cross
    the edge, then take the next edge of the opposite triangle. A manifold
    vertex has exactly one such orbit. Reduce each orbit by pointer doubling.
    """
    if edges is None:
        raw, order, _, _, counts = incidence(faces, TRI_EDGES)
        if not np.all(counts == 2):
            raise ValueError("vertex link check requires paired edges")
    else:
        raw, order = edges
    twin = np.empty(len(raw), dtype=np.intp)
    twin[order] = order.reshape(-1, 2)[:, ::-1].ravel()
    step = twin + 1 - 3 * (twin % 3 == 2)
    start = raw[:, 0]
    if not np.array_equal(start[step], start):
        raise ValueError("invalid half-edge orientation")
    ids = np.arange(len(raw))
    rep = ids
    for _ in range(int(np.bincount(start).max()).bit_length()):
        rep = np.minimum(rep, rep[step])
        step = step[step]
    fans = np.bincount(start[rep == ids], minlength=n)
    return int(np.count_nonzero(fans > 1))


def patch_measure(points, tri):
    """Area and centroid in SI. Center first to keep equal plane coordinates equal."""
    x, y, z = points[tri.T]
    area = 0.5 * np.linalg.norm(np.cross(y - x, z - x), axis=1)
    origin = np.minimum.reduce((x.min(axis=0), y.min(axis=0), z.min(axis=0)))
    local = ((x - origin) + (y - origin) + (z - origin)) / 3
    center = origin + np.average(local, weights=area, axis=0)
    return dict(area_m2=float(area.sum()), centroid_m=center.tolist())


def channel_key(patch, scale):
    """Ignore roundoff when ordering coplanar inlets, breaking ties by area."""
    if not patch:
        return ()
    return (*np.round(np.asarray(patch["centroid_m"]) / scale, 12), patch["area_m2"])


def _separate_lumens(domain, ids):
    """Report each isolated through channel separately in physical coordinates."""
    from .quality import _metrics

    vertex = np.full(len(domain.points), -1, dtype=int)
    vertex[domain.cells] = ids[:, None]
    if (vertex[domain.cells] != ids[:, None]).any():
        return [], False
    rows = []
    valid = True
    v, q = _metrics(domain.points, domain.cells)
    for i in range(2):
        use = (vertex[domain.faces] == i).all(axis=1)
        active = ids == i
        tags = domain.tags[use]
        faces = domain.faces[use]
        patches = {}
        passed = set(tags) == {1, 2, WALL}
        for tag in sorted(set(tags)):
            tri = faces[tags == tag]
            count = _surface(tri)["components"]
            patches[str(tag)] = dict(
                triangles=len(tri),
                components=count,
                **patch_measure(domain.points, tri),
            )
            if tag in (1, 2) and count != 1:
                passed = False
        rows.append(
            dict(
                cells=int(active.sum()),
                volume_m3=float(v[active].sum()),
                min_mean_ratio=float(q[active].min()),
                patches=patches,
                strict_pass=passed,
            )
        )
        valid &= passed
    # A spatial order is independent of the traversal order of the cell graph.
    scale = np.ptp(domain.points, axis=0).max()
    rows.sort(key=lambda row: channel_key(row["patches"].get("1"), scale))
    return rows, valid


def audit_domains(domains, *, geometry=None):
    """Audit already validated Tet4 domains, including each physical boundary tag.

    Domains require one face-connected component by default. A two-lumen
    tet_mesh must explicitly request two separated through channels, each
    with two connected caps and its own surface against a common solid.
    """
    expected = declared_components(geometry or {})
    if expected == 2 and (len(domains) != 2 or {d.region for d in domains} != {FLUID, SOLID}):
        raise ValueError("two lumens require a conforming tet_mesh with a common solid")
    report = {"format": 1, "strict_pass": True, "domains": {}}
    for domain in domains:
        from .quality import _tet_face_order

        order, paired = _tet_face_order(domain.cells)
        owners = order // 4
        ids = components(len(domain.cells), owners[:-1][paired], owners[1:][paired])
        sizes = np.sort(np.bincount(ids))[::-1].tolist()
        boundary = _surface(domain.faces, closed_nodes=len(domain.points))
        required = expected if domain.region == FLUID else 1
        passed = len(sizes) == required and not any(
            boundary.get(key)
            for key in (
                "open_edges",
                "nonmanifold_edges",
                "orientation_conflicts",
                "pinched_vertices",
            )
        )
        channels = None
        if passed and required == 2:
            channels, passed = _separate_lumens(domain, ids)
        report["strict_pass"] = report["strict_pass"] and passed
        report["domains"][domain.name] = {
            "region": int(domain.region),
            "tetrahedra": len(domain.cells),
            "components": len(sizes),
            "component_sizes": sizes,
            "boundary": boundary,
            **({"channels": channels} if channels is not None else {}),
            "patches": {
                str(tag): _surface(domain.faces[domain.tags == tag])
                for tag in np.unique(domain.tags)
            },
            "strict_pass": passed,
        }
    return report


def audit_bundle(directory):
    """Reconstruct topology only after the existing bundle verifier succeeds."""
    from .bundle import _read, check
    from .domains import split
    from .quality import analyze

    directory = Path(directory)
    if (directory / "hybrid.json").exists():
        raise ValueError(
            "topology currently supports Tet4; use the hybrid bundle's tet4/ directory"
        )
    check(directory)
    volume = _read(directory / "volume.vtu")
    boundary = _read(directory / "boundaries.vtu")
    points, cells = volume.points, volume.cells[0].data
    regions = volume.cell_data["RegionID"][0]
    tags = boundary.cell_data["BoundaryID"][0]
    analysis = analyze(points, cells, regions)
    geometry = load_json(directory / "recipe.json")["geometry"]
    return audit_domains(split(points, cells, regions, analysis, tags), geometry=geometry)
