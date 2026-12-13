"""Independent five-label dissection acceptance on a common-node Tet4 complex.

Face-connected tears and material boundaries are reconstructed from tetrahedra,
not from mesher-provided surface files or anatomical names alone.
"""
from pathlib import Path

import numpy as np

from .quality import _OUTWARD, _group_rows, analyze
from .topology import _surface

NAMES = {1: "true_lumen", 2: "false_lumen", 3: "flap", 4: "wall_and_caps", 5: "tears"}


def _components(n, left, right):
    if n >= 10000:
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
        except ImportError:
            pass
        else:
            graph = coo_matrix((np.ones(len(left), dtype=np.uint8), (left, right)),
                               shape=(n, n)).tocsr()
            return connected_components(graph, directed=False)[1]
    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(left, right):
        a, b = root(a), root(b)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    roots = np.array([root(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1].ravel()


def audit(points, cells, anatomy, tags=None, *, collision=False):
    """Report components, pair contact areas, tear-by-tear bridges and patch roles.

    Each lumen must be face-connected and separated from the other lumen except
    through explicit tear labels. Each tear component must contact both lumina
    through full faces. Solid label components are reported, not forced to one.
    """
    points, cells, anatomy = map(np.asarray, (points, cells, anatomy))
    if (anatomy.shape != (len(cells),) or anatomy.dtype.kind not in "iu"
            or set(anatomy) != set(NAMES)):
        raise ValueError("expected all five dissection anatomy labels")
    a = analyze(points, cells, anatomy)
    raw = cells[:, _OUTWARD].reshape(-1, 3)
    order, same = _group_rows(np.sort(raw, axis=1))
    left, right = order[:-1][same] // 4, order[1:][same] // 4
    same_label = anatomy[left] == anatomy[right]
    comp = _components(len(cells), left[same_label], right[same_label])
    # Normalize component IDs by the first cell identity, independent of traversal.
    first = np.full(int(comp.max()) + 1, len(cells), dtype=np.int64)
    np.minimum.at(first, comp, np.arange(len(cells)))
    index = np.argsort(first)
    remap = np.empty_like(index)
    remap[index] = np.arange(len(index))
    comp = remap[comp]
    counts = np.bincount(comp)
    vols = np.bincount(comp, weights=a.volumes)
    labels = anatomy[first[index]]
    f = a.faces
    owner, neighbor = a.owners, a.neighbors
    internal = neighbor >= 0
    l = anatomy[owner]
    r = np.zeros(len(f), dtype=anatomy.dtype)
    r[internal] = anatomy[neighbor[internal]]
    u, v, w = points[f.T]
    areas = np.linalg.norm(np.cross(v - u, w - u), axis=1) / 2
    failures, report = [], {"format": 1, "anatomy": {}, "contacts": {}, "tears": [],
                            "collision": "not_requested"}
    for tag, name in NAMES.items():
        selected = labels == tag
        forward, backward = l == tag, r == tag
        surface = _surface(np.vstack((f[forward], f[backward, ::-1])))
        info = {"name": name, "components": int(selected.sum()),
                "component_cell_counts": sorted(counts[selected].tolist(), reverse=True),
                "volume_m3": float(vols[selected].sum()), "boundary": surface}
        report["anatomy"][str(tag)] = info
        if tag in (1, 2) and info["components"] != 1:
            failures.append(f"{name} has disconnected components")
        if any(surface[key] for key in ("open_edges", "nonmanifold_edges", "orientation_conflicts")):
            failures.append(f"{name} material boundary is not a closed oriented edge manifold")

    pairs = np.sort(np.column_stack((l, r)), axis=1)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    area_by_pair = np.bincount(inverse, weights=areas)
    n_by_pair = np.bincount(inverse)
    for i, (x, y) in enumerate(unique):
        report["contacts"][f"{x}:{y}"] = {"triangles": int(n_by_pair[i]),
                                              "area_m2": float(area_by_pair[i])}
    if "1:2" in report["contacts"]:
        failures.append("true and false lumen share faces outside explicit tears")
    if "0:5" in report["contacts"]:
        failures.append("tear label touches the model exterior")
    for k in np.flatnonzero(labels == 5):
        forward = internal & (comp[owner] == k)
        backward = np.zeros(len(f), dtype=bool)
        backward[internal] = comp[neighbor[internal]] == k
        tear = {"component": int(k + 1), "tetrahedra": int(counts[k]),
                "volume_m3": float(vols[k]), "lumen_contact_area_m2": {}}
        for lumen in (1, 2):
            area = float(areas[(forward & (r == lumen)) | (backward & (l == lumen))].sum())
            tear["lumen_contact_area_m2"][str(lumen)] = area
            if area <= 0:
                failures.append(f"tear component {k + 1} does not connect lumen {lumen}")
        report["tears"].append(tear)

    if tags is not None:
        # Region-boundary face IDs are different from anatomy-face IDs. Join by
        # exact sorted node IDs and only report exterior patch ownership.
        regions = np.where(np.isin(anatomy, [1, 2, 5]), 10, 20)
        physical = analyze(points, cells, regions)
        tags = np.asarray(tags)
        if tags.shape != (len(physical.faces),):
            raise ValueError("physical boundary tags do not match mesh")
        exterior = physical.neighbors < 0
        label = anatomy[physical.owners[exterior]]
        patch = tags[exterior]
        report["exterior_patches"] = {
            str(int(t)): sorted(set(int(v) for v in label[patch == t])) for t in np.unique(patch)
        }

    if collision:
        from .collision import check_intersections

        # Exactly one copy of every anatomical interface, plus the exterior.
        # Triple lines are legal; intersections beyond common simplices are not.
        try:
            check_intersections(points, f, context="dissection anatomical complex")
        except ValueError as exc:
            report["collision"] = "failed"
            failures.append(str(exc))
        else:
            report["collision"] = "passed"
    report["failures"] = failures
    report["strict_pass"] = not failures
    return report


def audit_bundle(directory, *, collision=False):
    from .bundle import _read, check

    directory = Path(directory)
    check(directory)
    volume = _read(directory / "volume.vtu")
    boundary = _read(directory / "boundaries.vtu")
    if "AnatomyID" not in volume.cell_data:
        raise ValueError("bundle has no five-label dissection anatomy")
    return audit(volume.points, volume.cells_dict["tetra"], volume.get_cell_data("AnatomyID", "tetra"),
                 boundary.cell_data["BoundaryID"][0], collision=collision)
