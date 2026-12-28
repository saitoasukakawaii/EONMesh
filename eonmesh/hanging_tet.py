"""Single-generation local red refinement with explicit hanging-node constraints."""

from pathlib import Path

import meshio
import numpy as np

from . import mesh_archive
from .ale_motion import _matrix
from .bundle_io import _hash
from .edge_contraction import _face_key
from .midpoint_constraints import prolongation
from .quality import _face_vertices, _tet_face_order, analyze
from .schema import keys, load_json
from .tet_subdivision import _graph, _red, _split_face, settings
from .transform import _input


def _constrained_operator(p, t, volumes, facets, cs):
    """Check exact linear fields by the boundary flux identity on the physical skin."""
    free, P = prolongation(len(p), cs)
    K = P.T @ _matrix(p, t, volumes, "diffusion") @ P
    x = p - p.mean(axis=0)
    flux = np.zeros_like(x)
    a, b, c = x[facets.T]
    np.add.at(flux, facets, (np.cross(b - a, c - a) / 6)[:, None, :])
    rhs = P.T @ flux
    err = float(np.linalg.norm(K @ x[free] - rhs) / max(np.linalg.norm(rhs), 1e-300))
    if not np.isfinite(err) or err > 1e-9:
        raise ValueError("constrained linear diffusion patch test failed")
    K = K.tocsr()
    K.sort_indices()
    return free, P, K, err


def _traces(t, a, r, labels, selected, mid, b, parent):
    # Unmatched coarse and fine subfaces are not exterior boundaries.
    order, pair = _tet_face_order(t)
    left, right = order[:-1][pair], order[1:][pair]
    miss = selected[left // 4] != selected[right // 4]
    big = np.where(selected[left[miss] // 4], right[miss], left[miss])
    coarse = _face_vertices(t, big)
    coarse_ids = []
    children = []
    available = {_face_key(f): i for i, f in enumerate(b.faces)}

    def take(f, owner, other=-1):
        k = available.pop(_face_key(f), None)
        if k is None or int(parent[b.owners[k]]) != owner:
            raise ValueError("unmatched hanging face orientation or owner")
        n = b.neighbors[k]
        if (int(parent[n]) if n >= 0 else -1) != other:
            raise ValueError("hanging face neighbor differs")
        return k

    for f, i, j in zip(
        coarse.tolist(),
        big // 4,
        np.where(selected[left[miss] // 4], left[miss], right[miss]) // 4,
        strict=True,
    ):
        if r[i] != r[j]:
            raise ValueError("nonconforming material interface")
        k = take(f, i)
        coarse_ids.append(k)
        child = [take(face[::-1], j) for face in _split_face(f, mid)]
        if len(child) != 4:
            raise ValueError("expected four fine trace triangles")
        children.append(child)
    physical = []
    tags = []
    for f, i, j, v in zip(a.faces.tolist(), a.owners, a.neighbors, labels, strict=True):
        for tri in _split_face(f, mid) if selected[i] else [f]:
            physical.append(take(tri, i, j))
            tags.append(int(v))
    if available:
        raise ValueError("unexpected crack in refined domain")
    children = np.asarray(children, dtype=int).reshape(-1, 4)
    ids = np.asarray(coarse_ids, dtype=int)
    return (
        np.asarray(physical),
        np.asarray(tags),
        dict(
            coarse_faces=b.faces[ids],
            fine_faces=b.faces[children],
            coarse_cells=b.owners[ids],
            fine_cells=b.owners[children],
        ),
    )


def refine(
    p, t, r, labels, selected, *, max_cells=1000000, min_quality=0.0, nodal=None, density=None
):
    p, t, r, labels, selected = map(np.asarray, (p, t, r, labels, selected))
    a = analyze(p, t, r)
    if (
        labels.shape != (len(a.faces),)
        or labels.dtype.kind not in "iu"
        or labels.min() < 1
        or selected.dtype.kind != "b"
        or selected.shape != (len(t),)
        or not selected.any()
    ):
        raise ValueError("expected at least one marked tetrahedron and valid labels")
    p, t = p.astype(float), t.astype(np.int64)
    high = selected.copy()
    both = a.neighbors >= 0
    i, j = a.owners[both], a.neighbors[both]
    while np.any(high[i] != high[j]):
        take = high[i] | high[j]
        high[i[take]] = True
        high[j[take]] = True
    if len(t) + 7 * high.sum() > max_cells:
        raise ValueError("hanging refinement exceeds max_cells")
    edges, index, _ = _graph(p, t)
    active = np.unique(index[high])
    edge_ids = np.full(len(edges), -1, dtype=np.int64)
    edge_ids[active] = np.arange(len(active)) + len(p)
    mid = {
        tuple(row): int(i) for row, i in zip(edges[active].tolist(), edge_ids[active], strict=True)
    }
    shared = np.intersect1d(active, index[~high])
    x = np.vstack((p, p[edges[active]].mean(axis=1)))
    red, counts = _red(x, t[high], edge_ids[index[high]])
    c = np.vstack((t[~high], red))
    parent = np.r_[np.flatnonzero(~high), np.repeat(np.flatnonzero(high), 8)]
    s = r[parent]
    b = analyze(x, c, s, min_mean_ratio=min_quality)
    if not np.allclose(np.bincount(parent, weights=b.volumes), a.volumes, rtol=1e-11, atol=0):
        raise ValueError("hanging refinement parent volume differs")
    ids, tags, trace = _traces(t, a, r, labels, high, mid, b, parent)
    cs = dict(
        slaves=edge_ids[shared],
        masters=edges[shared],
        weights=np.full((len(shared), 2), 0.5),
        cell_parent=parent,
        midpoint_edges=edges[active],
        **trace,
    )
    free, P, K, err = _constrained_operator(x, c, b.volumes, b.faces[ids[b.neighbors[ids] < 0]], cs)
    cs.update(free=free)
    mat = {}
    for key, M in (("K", K), ("P", P)):
        for member in ("shape", "data", "indices", "indptr"):
            mat[key + "_" + member] = np.asarray(getattr(M, member))
    slave = np.zeros(len(x), dtype=np.int32)
    slave[cs["slaves"]] = 1
    pd = {"Hanging": slave}
    cd = {"RegionID": [s], "ParentCellID": [parent], "Depth": [high[parent].astype(np.int32)]}
    for name, v, n in (("nodal", nodal, len(p)), ("cell_density", density, len(t))):
        if v is None:
            continue
        v = np.asarray(v)
        if (
            v.ndim not in (1, 2)
            or len(v) != n
            or not v.size
            or v.dtype.kind not in "iuf"
            or not np.isfinite(v).all()
        ):
            raise ValueError("invalid field on hanging tetrahedra")
        if name == "nodal":
            y = np.concatenate((v, v[edges[active]].mean(axis=1)))
            if not np.allclose(P @ y[free], y, rtol=1e-12, atol=0):
                raise ValueError("field violates hanging-node constraint")
            pd["MaterialP1"] = y
        else:
            cd["DensityP0"] = [v[parent]]
    volume = meshio.Mesh(x, [("tetra", c)], point_data=pd, cell_data=cd)
    skin = meshio.Mesh(
        x,
        [("triangle", b.faces[ids])],
        cell_data={
            "BoundaryID": [tags],
            "OwnerRegion": [s[b.owners[ids]]],
            "OtherSideID": [np.where(b.neighbors[ids] >= 0, 13, 0)],
        },
    )
    row = dict(
        format=1,
        original_cells=len(t),
        cells=len(c),
        requested=int(selected.sum()),
        refined=int(high.sum()),
        slaves=len(shared),
        coarse_faces=len(trace["coarse_cells"]),
        free_nodes=len(free),
        diagonals=counts.tolist(),
        flux_patch_error=err,
        min_mean_ratio=float(b.mean_ratio.min()),
        requires_constraints=bool(len(shared)),
    )
    return (
        {"hanging.vtu": volume, "boundaries.vtu": skin},
        {"constraints.npz": cs, "operators.npz": mat},
        row,
    )


def _compute(source, fields, config):
    keys(config, (), ("max_cells", "min_mean_ratio", "refine_above", "regions"))
    cfg = settings(config)
    src, inp = Path(source), Path(fields)
    digests = _hash(src / "manifest.json"), _hash(inp)
    p, t, r, _, labels, _ = _input(src)
    with np.load(inp, allow_pickle=False) as z:
        if "error" not in z or set(z.files) - {"error", "nodal", "cell_density"}:
            raise ValueError("hanging refinement requires per-cell error")
        error = z["error"]
        if (
            error.shape != (len(t),)
            or error.dtype.kind not in "iuf"
            or not np.isfinite(error).all()
            or np.any(error < 0)
        ):
            raise ValueError("invalid hanging refinement indicators")
        selected = (error > cfg["refine_above"]) & np.isin(r, cfg["regions"])
        result = refine(
            p,
            t,
            r,
            labels,
            selected,
            max_cells=cfg["max_cells"],
            min_quality=cfg["min_mean_ratio"],
            nodal=z.get("nodal"),
            density=z.get("cell_density"),
        )
    if digests != (_hash(src / "manifest.json"), _hash(inp)):
        raise ValueError("hanging refinement input changed")
    result[-1].update(source_manifest_sha256=digests[0], fields_sha256=digests[1], settings=config)
    return result


def export(source, fields, config, dest):
    return mesh_archive.publish(dest, "hanging.json", *_compute(source, fields, config))


def verify(source, fields, dest):
    cfg = load_json(Path(dest) / "hanging.json")["settings"]
    return mesh_archive.replay(dest, "hanging.json", *_compute(source, fields, cfg))
