"""Import a precomputed, common-node, five-anatomy Tet4 research mesh.

No remeshing, repair, coordinate matching, or boundary-role inference.
EONMesh validates all cells, orientations, exterior tags and shared FSI nodes.
"""
import numpy as np

from .config import FLUID, SOLID, keys


def generate(config, scale, source):
    keys(config, ("type", "path"), ("backend",))
    backend = config.get("backend", "python")
    if backend not in ("python", "native"):
        raise ValueError("labelled_tet backend must be python or native")
    if config["type"] != "labelled_tet" or source is None:
        raise ValueError("labelled_tet requires a source NPZ")
    with np.load(source, allow_pickle=False) as data:
        if set(data.files) != {"format", "points", "cells", "anatomy", "exterior_faces", "exterior_tags"}:
            raise ValueError("invalid labelled Tet4 NPZ fields")
        version = data["format"]
        if version.shape != () or version.dtype.kind not in "iu" or version.item() != 1:
            raise ValueError("unsupported labelled Tet4 format")
        points, cells, anatomy, faces, tags = (
            data[k] for k in ("points", "cells", "anatomy", "exterior_faces", "exterior_tags")
        )
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "iuf":
        raise ValueError("points must be an N-by-3 real array")
    if cells.ndim != 2 or cells.shape[1] != 4 or cells.dtype.kind not in "iu":
        raise ValueError("cells must be an M-by-4 integer array")
    if backend == "native":
        from _eonmesh import from_medimage

        return from_medimage(points, cells, anatomy, faces, tags, scale)
    if anatomy.shape != (len(cells),) or anatomy.dtype.kind not in "iu" or set(anatomy) != {1, 2, 3, 4, 5}:
        raise ValueError("expected all five dissection anatomy IDs")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu" or not len(faces):
        raise ValueError("exterior_faces must be a nonempty K-by-3 integer array")
    if tags.shape != (len(faces),) or tags.dtype.kind not in "iu":
        raise ValueError("one integer exterior tag per triangle required")
    if faces.min() < 0 or faces.max() >= len(points):
        raise ValueError("exterior vertex index out of range")
    canonical = np.sort(faces, axis=1)
    if np.any(canonical[:, 1:] == canonical[:, :-1]) or len(np.unique(canonical, axis=0)) != len(canonical):
        raise ValueError("duplicate or degenerate exterior triangle")
    if not all(t in (1, 2, 11, 12, 14) or 100 <= t <= 2147483647 for t in tags.tolist()):
        raise ValueError("invalid exterior tag; FSI tag 3 is reserved for the shared interface")
    regions = np.where(np.isin(anatomy, (1, 2, 5)), FLUID, SOLID)
    boundary = dict(zip(map(tuple, canonical.tolist()), tags.tolist()))
    return points.astype(float) * scale, cells.astype(np.int64), regions, boundary, anatomy.astype(np.int64)
