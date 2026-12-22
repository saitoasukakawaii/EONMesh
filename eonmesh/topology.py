"""Read-only face-connected volume and edge-connected boundary topology audit."""

from pathlib import Path

import numpy as np

_TET_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
_TRI_EDGES = np.array([[0, 1], [1, 2], [2, 0]])


def _incidence(elements, sides):
    """Sort unoriented entities while retaining element and orientation identity."""
    raw = elements[:, sides].reshape(-1, sides.shape[1])
    canonical = np.sort(raw, axis=1)
    order = np.lexsort(canonical.T[::-1])
    ordered = canonical[order]
    paired = np.all(ordered[:-1] == ordered[1:], axis=1)
    starts = np.flatnonzero(np.r_[True, ~paired])
    counts = np.diff(np.r_[starts, len(order)])
    return raw, order, paired, starts, counts


def _component_sizes(n, owners, paired):
    """Union only elements sharing a complete face/edge, not just a vertex."""
    # Sparse compiled graph traversal for large meshes when SciPy is installed.
    # Keep the dependency-free union-find for the base package and small graphs.
    if n >= 10000:
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
        except ImportError:
            pass
        else:
            left, right = owners[:-1][paired], owners[1:][paired]
            graph = coo_matrix((np.ones(len(left), dtype=np.uint8), (left, right)),
                               shape=(n, n)).tocsr()
            _, labels = connected_components(graph, directed=False)
            return np.sort(np.bincount(labels))[::-1].tolist()
    parent = list(range(n))
    size = [1] * n

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(owners[:-1][paired].tolist(), owners[1:][paired].tolist()):
        a, b = root(a), root(b)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    return sorted((size[i] for i in range(n) if parent[i] == i), reverse=True)


def _surface(faces):
    raw, order, paired, starts, counts = _incidence(faces, _TRI_EDGES)
    sizes = _component_sizes(len(faces), order // 3, paired)
    two = starts[counts == 2]
    direction = raw[order, 0] < raw[order, 1]
    return {
        "triangles": len(faces),
        "components": len(sizes),
        "component_sizes": sizes,
        "open_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "orientation_conflicts": int(np.count_nonzero(direction[two] == direction[two + 1])),
    }


def _separate_lumens(domain,order,paired):
    """Each side must have its own inlet, outlet and shared solid interface."""
    from .anatomy import _components
    owners=order//4
    ids=_components(len(domain.cells),owners[:-1][paired],owners[1:][paired])
    vertex=np.full(len(domain.points),-1,dtype=int)
    vertex[domain.cells]=ids[:,None]
    if (vertex[domain.cells]!=ids[:,None]).any():
        return False
    for i in range(2):
        use=(vertex[domain.faces]==i).all(axis=1)
        if set(domain.tags[use])!={1,2,3}:
            return False
        for tag in (1,2):
            if _surface(domain.faces[use&(domain.tags==tag)])["components"]!=1:
                return False
    return True


def audit_domains(domains,*,geometry=None):
    """Audit already validated Tet4 domains, including each physical boundary tag.

    Domains require one face-connected component by default. A two-lumen
    tet_mesh must explicitly request two separated through channels, each
    with two connected caps and its own surface against a common solid.
    """
    expected=(geometry or {}).get("fluid_components",1)
    if type(expected)!=int or expected not in (1,2):
        raise ValueError("expected one or two fluid components")
    if expected==2 and (geometry["type"]!="tet_mesh" or {d.region for d in domains}!={10,20}):
        raise ValueError("two lumens require a conforming tet_mesh with a common solid")
    report = {"format": 1, "strict_pass": True, "domains": {}}
    for domain in domains:
        from .quality import _tet_face_order

        order, paired = _tet_face_order(domain.cells)
        sizes = _component_sizes(len(domain.cells), order // 4, paired)
        boundary = _surface(domain.faces)
        required=expected if domain.region==10 else 1
        passed = len(sizes) == required and not any(
            boundary[key] for key in ("open_edges", "nonmanifold_edges", "orientation_conflicts")
        )
        if passed and required==2:
            passed=_separate_lumens(domain,order,paired)
        report["strict_pass"] = report["strict_pass"] and passed
        report["domains"][domain.name] = {
            "region": int(domain.region),
            "tetrahedra": len(domain.cells),
            "components": len(sizes),
            "component_sizes": sizes,
            "boundary": boundary,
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
        raise ValueError("topology currently supports Tet4; use the hybrid bundle's tet4/ directory")
    check(directory)
    volume = _read(directory / "volume.vtu")
    boundary = _read(directory / "boundaries.vtu")
    points, cells = volume.points, volume.cells[0].data
    regions = volume.cell_data["RegionID"][0]
    tags = boundary.cell_data["BoundaryID"][0]
    analysis = analyze(points, cells, regions)
    from .schema import load_json
    geometry=load_json(directory/"recipe.json")["geometry"]
    return audit_domains(split(points, cells, regions, analysis, tags),geometry=geometry)
