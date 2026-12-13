"""Deterministic Tet4 partition, one face-ghost layer and explicit ownership.

Portable preparation artifacts, not an EONSim/PETSc distributed mesh format.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from .bundle import _hash, _read, _write_json, check
from .config import load_json
from .quality import _tet_face_order, analyze


def _adjacency(cells):
    order, paired = _tet_face_order(cells)
    return order[:-1][paired] // 4, order[1:][paired] // 4


def partition_cells(points, cells, parts):
    """Recursive coordinate bisection, deterministic ID tie-breaking."""
    n = len(cells)
    if type(parts) is not int or not 1 <= parts <= min(n, 4096):
        raise ValueError("parts must be an integer in [1,min(cells,4096)]")
    centers = np.empty((n, 3), dtype=float)
    for begin in range(0, n, 131072):
        end = min(begin + 131072, n)
        centers[begin:end] = points[cells[begin:end]].mean(axis=1)
    owner = np.empty(n, dtype=np.int32)

    def divide(ids, low, high):
        if high - low == 1:
            owner[ids] = low
            return
        count = high - low
        middle = low + count // 2
        spans = [np.ptp(centers[ids, axis]) for axis in range(3)]
        axis = int(np.argmax(spans))
        ordered = ids[np.lexsort((ids, centers[ids, axis]))]
        # Allocate floor/ceil per rank, rather than accumulating rounding error.
        q, extra = divmod(n, parts)
        split = q * (middle - low) + max(0, min(middle, extra) - low)
        divide(ordered[:split], low, middle)
        divide(ordered[split:], middle, high)

    divide(np.arange(n), 0, parts)
    return owner


def _load(directory):
    directory = Path(directory)
    if (directory / "hybrid.json").exists():
        raise ValueError("partition supports Tet4; use the hybrid tet4/ companion")
    check(directory)
    volume = _read(directory / "volume.vtu")
    surface = _read(directory / "boundaries.vtu")
    points, cells = volume.points, volume.cells[0].data
    regions = volume.cell_data["RegionID"][0]
    a = analyze(points, cells, regions)
    tags = surface.cell_data["BoundaryID"][0]
    anatomy = volume.cell_data.get("AnatomyID")
    return points, cells, regions, a, tags, None if anatomy is None else anatomy[0]


def _layout(data, parts):
    points, cells, regions, a, tags, anatomy = data
    owner = partition_cells(points, cells, parts)
    left, right = _adjacency(cells)
    cut = owner[left] != owner[right]
    node_owner = np.full(len(points), parts, dtype=np.int32)
    for start in range(0,len(cells),131072):
        end = min(start+131072,len(cells))
        np.minimum.at(node_owner,cells[start:end].ravel(),np.repeat(owner[start:end],4))
    # Pre-sort owned cells, cross-rank ghost requests and physical faces once.
    cell_order = np.argsort(owner, kind="stable")
    cell_offsets = np.r_[0, np.cumsum(np.bincount(owner, minlength=parts))]
    ghost_pairs = np.column_stack((np.r_[owner[left[cut]], owner[right[cut]]],
                                  np.r_[right[cut], left[cut]]))
    ghost_pairs = np.unique(ghost_pairs, axis=0)
    ghost_offsets = np.r_[0, np.cumsum(np.bincount(ghost_pairs[:, 0], minlength=parts))]
    face_owner = owner[a.owners]
    face_neighbor = np.full(len(a.faces), -1, dtype=np.int32)
    shared = a.neighbors >= 0
    face_neighbor[shared] = owner[a.neighbors[shared]]
    # Include a physical interface face in both incident partitions.
    cross_interface = shared & (face_owner != face_neighbor)
    face_pairs = np.column_stack((np.r_[face_owner, face_neighbor[cross_interface]],
                                  np.r_[np.arange(len(a.faces)), np.flatnonzero(cross_interface)]))
    face_pairs = face_pairs[np.lexsort((face_pairs[:, 1], face_pairs[:, 0]))]
    face_offsets = np.r_[0, np.cumsum(np.bincount(face_pairs[:, 0], minlength=parts))]
    return owner, node_owner, int(cut.sum()), cell_order, cell_offsets, ghost_pairs, ghost_offsets, face_pairs, face_offsets


def _rank(data, layout, rank):
    points, cells, regions, a, tags, anatomy = data
    owner, node_owner, _, order, offsets, ghosts, goff, faces, foff = layout
    owned = order[offsets[rank]:offsets[rank + 1]]
    ghost = ghosts[goff[rank]:goff[rank + 1], 1]
    ids = np.sort(np.r_[owned, ghost])
    nodes, local = np.unique(cells[ids].ravel(), return_inverse=True)
    fields = {"GlobalCellID": [ids + 1], "OwnerRank": [owner[ids]],
              "vtkGhostType": [(owner[ids] != rank).astype(np.uint8)],
              "RegionID": [regions[ids]]}
    if anatomy is not None:
        fields["AnatomyID"] = [anatomy[ids]]
    volume = meshio.Mesh(points[nodes], [("tetra", local.reshape(-1, 4))],
                        point_data={"GlobalNodeID": nodes + 1, "OwnerRank": node_owner[nodes]},
                        cell_data=fields)
    fids = faces[foff[rank]:foff[rank + 1], 1]
    fnodes, flocal = np.unique(a.faces[fids].ravel(), return_inverse=True)
    boundary = None
    if len(fids):
        boundary = meshio.Mesh(points[fnodes], [("triangle", flocal.reshape(-1, 3))],
                               point_data={"GlobalNodeID": fnodes + 1, "OwnerRank": node_owner[fnodes]},
                               cell_data={"GlobalFaceID": [fids + 1], "BoundaryID": [tags[fids]],
                                          "OtherSideID": [np.where(a.neighbors[fids] >= 0, 13, 0)],
                                          "OwnerCellID": [a.owners[fids] + 1],
                                          "NeighborCellID": [a.neighbors[fids] + 1],
                                          "OwnerRegion": [regions[a.owners[fids]]]})
    stats = {"owned_cells": len(owned), "ghost_cells": len(ghost), "points": len(nodes),
             "owned_points": int(np.count_nonzero(node_owner[nodes] == rank)),
             "physical_faces": len(fids)}
    return volume, boundary, stats


def _same_mesh(actual, expected):
    return (np.array_equal(actual.points, expected.points)
            and [b.type for b in actual.cells] == [b.type for b in expected.cells]
            and all(np.array_equal(a.data, b.data) for a, b in zip(actual.cells, expected.cells))
            and actual.point_data.keys() == expected.point_data.keys()
            and all(np.array_equal(actual.point_data[k], v) for k, v in expected.point_data.items())
            and actual.cell_data.keys() == expected.cell_data.keys()
            and all(len(actual.cell_data[k]) == len(v) and all(np.array_equal(x, y)
                    for x, y in zip(actual.cell_data[k], v)) for k, v in expected.cell_data.items()))


def _verify(source, directory, data):
    directory = Path(directory)
    report = load_json(directory / "partition.json")
    parts = report["parts"]
    layout = _layout(data, parts)
    if (report.get("format") != 1 or report.get("method") != "rcb" or
            report.get("ghost_layers") != 1 or report.get("source_manifest_sha256") != _hash(Path(source) / "manifest.json")
            or report.get("cut_faces") != layout[2]):
        raise ValueError("partition metadata differs from source")
    files, stats = {}, {}
    for rank in range(parts):
        volume, boundary, info = _rank(data, layout, rank)
        stats[str(rank)] = info
        for suffix, expected in (("volume", volume), ("boundary", boundary)):
            if expected is None:
                continue
            name = f"rank-{rank:04d}-{suffix}.vtu"
            path = directory / name
            files[name] = _hash(path)
            if files[name] != report.get("sha256", {}).get(name):
                raise ValueError(f"partition SHA-256 mismatch: {name}")
            if not _same_mesh(_read(path), expected):
                raise ValueError(f"partition geometry or ownership mismatch: {name}")
    if (files != report.get("sha256") or stats != report.get("ranks")
            or {p.name for p in directory.iterdir()} != set(files) | {"partition.json"}):
        raise ValueError("partition receipt or file set mismatch")
    return report


def export_partition(source, destination, parts, *, workers=1):
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("partition workers must be in [1,32]")
    source, dest = Path(source), Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    data = _load(source)
    digest = _hash(source / "manifest.json")
    layout = _layout(data, parts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".eonmesh-partition-") as tmp:
        stage = Path(tmp) / "partition"
        stage.mkdir()
        def write_rank(rank):
            volume, boundary, info = _rank(data, layout, rank)
            meshio.write(stage / f"rank-{rank:04d}-volume.vtu", volume)
            if boundary is not None:
                meshio.write(stage / f"rank-{rank:04d}-boundary.vtu", boundary)
            return str(rank),info

        if workers == 1:
            stats = dict(map(write_rank,range(parts)))
        else:
            from concurrent.futures import ThreadPoolExecutor

            # One independent file set per rank, no concurrent shared writer.
            # Exceptions cancel publication; the entire temporary stage is removed.
            with ThreadPoolExecutor(max_workers=min(workers,parts)) as pool:
                stats = dict(pool.map(write_rank,range(parts)))
        report = {"format": 1, "method": "rcb", "parts": parts, "ghost_layers": 1,
                  "cut_faces": layout[2], "source_manifest_sha256": digest, "ranks": stats,
                  "sha256": {p.name: _hash(p) for p in stage.iterdir()}}
        _write_json(stage / "partition.json", report)
        _verify(source, stage, data)
        if _hash(source / "manifest.json") != digest:
            raise ValueError("source bundle changed during partition")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return report


def check_partition(source, directory):
    return _verify(source, directory, _load(source))
