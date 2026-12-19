"""Translate a single conforming mesh into independent EONSim domains."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .schema import EXTERIOR, FLUID, INTERFACE, SOLID, WALL, is_outlet


@dataclass
class Domain:
    name: str
    region: int
    global_ids: np.ndarray
    points: np.ndarray
    cells: np.ndarray
    faces: np.ndarray
    tags: np.ndarray


def label_faces(analysis, exterior_tags):
    """Join by vertex identity, never by a nearest face or a coordinate tolerance."""
    outside = analysis.neighbors == -1
    if len(exterior_tags) != int(outside.sum()):
        raise ValueError("exterior boundary triangle count mismatch")
    tags = np.full(len(outside), WALL, dtype=np.int64)
    try:
        tags[outside] = [
            exterior_tags[tuple(f)] for f in np.sort(analysis.faces[outside], axis=1).tolist()
        ]
    except KeyError as exc:
        raise ValueError(f"missing exterior face {exc}") from exc
    return tags


def _local(name, region, points, cells, faces, tags):
    ids = np.unique(cells)
    local = np.full(len(points), -1)
    local[ids] = np.arange(len(ids))
    if np.any(local[faces] < 0):
        raise ValueError("boundary node unused by the owning domain")
    return Domain(name, region, ids, points[ids], local[cells], local[faces], tags)


def split(points, cells, regions, analysis, tags):
    fsi = SOLID in regions
    if not np.all(np.isin(regions, [FLUID, SOLID])) or FLUID not in regions:
        raise ValueError("expected region 10 and optional region 20")
    interface = analysis.neighbors >= 0
    if fsi and not interface.any():
        raise ValueError("solid and fluid must have a conforming interface")
    fluid = regions[analysis.owners] == FLUID
    if fsi and not np.array_equal((tags == WALL) & fluid, interface):
        raise ValueError("tag 3 in FSI is reserved for the shared interface")
    fluid_tags = set(map(int, tags[fluid]))
    outlets = sorted(t for t in fluid_tags if is_outlet(t))
    if (
        WALL not in fluid_tags
        or fluid_tags - {1, WALL, *outlets}
        or ((fsi or fluid_tags != {WALL}) and (1 not in fluid_tags or not outlets))
    ):
        raise ValueError("expected fluid inlet 1, outlet 2 or >=100, wall 3, or a closed wall")
    domains = [
        _local("fluid", FLUID, points, cells[regions == FLUID], analysis.faces[fluid], tags[fluid])
    ]
    if fsi:
        if set(tags[~fluid]) != {11, 12, EXTERIOR}:
            raise ValueError("solid exterior requires end tags 11, 12 and outer wall 14")
        solid_faces = np.vstack((analysis.faces[~fluid], analysis.faces[interface, ::-1]))
        solid_tags = np.r_[tags[~fluid], np.full(interface.sum(), INTERFACE)]
        domains.append(
            _local("solid", SOLID, points, cells[regions == SOLID], solid_faces, solid_tags)
        )
        shared = np.intersect1d(domains[0].global_ids, domains[1].global_ids)
        if not np.array_equal(shared, np.unique(analysis.faces[interface])):
            raise ValueError("domains share nodes outside the interface")
    return domains


def interface_pairs(fluid, solid, tolerance=1e-10, *, backend="python"):
    """Check exact correspondence plus EONSim's max-norm search uniqueness."""
    ff = fluid.faces[fluid.tags == WALL]
    sf = solid.faces[solid.tags == INTERFACE]
    if backend == "native":
        from ._native import core
        return core().match(fluid.points, ff, solid.points, sf, tolerance)
    if backend != "python":
        raise ValueError("unknown interface backend")
    left, right = np.unique(ff), np.unique(sf)
    positions = {tuple(fluid.points[i]): i for i in left}
    if not len(left) or len(left) != len(right) or len(positions) != len(left):
        raise ValueError("FSI interface node counts differ or are empty")
    positions_by_bin = {}
    offsets = tuple(product((-1, 0, 1), repeat=3))
    for p in positions:
        bucket = tuple(int(x) for x in np.floor(np.array(p) / tolerance))
        if any(abs(x) > 2**62 - 1 for x in bucket):
            raise ValueError("coordinates outside EONSim interface search range")
        for di, dj, dk in offsets:
            key = (bucket[0] + di, bucket[1] + dj, bucket[2] + dk)
            if key in positions_by_bin and np.max(np.abs(positions_by_bin[key] - p)) <= tolerance:
                raise ValueError("ambiguous FSI match at tolerance 1e-10 m")
        positions_by_bin[bucket] = np.array(p)
    remap = np.full(len(solid.points), -1)
    try:
        remap[right] = [positions[tuple(solid.points[i])] for i in right]
    except KeyError as exc:
        raise ValueError("unmatched FSI coordinates") from exc
    if len(np.unique(remap[right])) != len(left):
        raise ValueError("non-bijective FSI node mapping")

    def oriented(rows):
        # Three cyclic permutations are equivalent. A reflection changes the normal.
        return sorted(
            (b, c, a) if b < min(a, c) else (c, a, b) if c < min(a, b) else (a, b, c)
            for a, b, c in rows.tolist()
        )

    if oriented(ff) != oriented(remap[sf[:, ::-1]]):
        raise ValueError("FSI interface triangles differ or normals are not opposite")
    order = np.argsort(remap[right])
    return np.column_stack((remap[right][order], right[order])) + 1


def patch_stats(domains):
    patches = {}
    for domain in domains:
        a, b, c = domain.points[domain.faces.T]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
        for tag in np.unique(domain.tags):
            mask = domain.tags == tag
            patches[str(tag)] = {
                "domain": domain.name,
                "triangles": int(mask.sum()),
                "area_m2": float(area[mask].sum()),
            }
    return patches


def solver_fragment(domains):
    cfg = {"mesh": "fluid.msh"}
    if len(domains) == 2:
        outlets = [int(t) for t in np.unique(domains[0].tags) if is_outlet(t)]

        def constraints(tags):
            return [{"tag": t, "components": [0, 1, 2]} for t in tags]

        cfg["fsi"] = {
            "body": "elastic",
            "domains": {
                "solid_mesh": "solid.msh",
                "fluid_region": FLUID,
                "solid_region": SOLID,
                "fluid_interface": WALL,
                "solid_interface": INTERFACE,
                "match_tolerance": 1e-10,
                "pressure_tags": outlets,
                "fluid_constraints": [],
                "mesh_constraints": constraints([1, *outlets]),
                "solid_constraints": constraints([11, 12]),
            },
        }
    return cfg
