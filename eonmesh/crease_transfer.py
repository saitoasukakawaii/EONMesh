"""Nested P1 wall displacements and the opposite transpose for interface loads."""

import numpy as np

from .channel_transfer import identify
from .mortar import _fields
from .schema import WALL


def _operator(source_nodes, nodes, start, parents):
    """Compress the ancestry of each midpoint into at most three P1 weights."""
    count = len(source_nodes)
    if (
        len(nodes) != count + len(parents)
        or not np.array_equal(nodes[:count], source_nodes)
        or not np.array_equal(nodes[count:], np.arange(start, start + len(parents)))
    ):
        raise ValueError("wall ancestry lost a node or introduced an interior midpoint")
    idx = np.zeros((len(nodes), 3), dtype=np.int64)
    weight = np.zeros_like(idx, dtype=float)
    idx[:count, 0] = np.arange(count)
    weight[:count, 0] = 1
    end = parents[:, [0, 2]]
    local = np.searchsorted(nodes, end)
    if (
        np.any(local >= len(nodes))
        or not np.array_equal(nodes[local], end)
        or not np.array_equal(parents, np.repeat(end, 2, axis=1))
        or np.any(local >= count + np.arange(len(local))[:, None])
    ):
        raise ValueError("invalid wall midpoint ancestry")
    for i, (a, b) in enumerate(local, start=count):
        row = {}
        for k in (a, b):
            for j, w in zip(idx[k], weight[k], strict=True):
                if w:
                    row[j] = row.get(j, 0.0) + 0.5 * w
        if len(row) > 3:
            raise ValueError("wall midpoint interpolates across a source edge")
        for slot, (j, w) in enumerate(sorted(row.items())):
            idx[i, slot], weight[i, slot] = j, w
    return idx, weight


def _area(p, t):
    x, y, z = p[t.T]
    return np.linalg.norm(np.cross(y - x, z - x), axis=1) / 2


def build(source, refined, history, channels):
    p, t, r, a, tags = source
    x, _, _, b, codes = refined
    src = np.flatnonzero(tags == WALL)
    dst = history["wall_boundary_ids"]
    if not np.array_equal(dst, np.flatnonzero(codes == WALL)):
        raise ValueError("refined wall IDs differ")
    parent = np.searchsorted(src, history["wall_parent"])
    if np.any(parent >= len(src)) or not np.array_equal(src[parent], history["wall_parent"]):
        raise ValueError("missing wall face ancestry")
    original, fi = np.unique(a.faces[src], return_inverse=True)
    nodes, fj = np.unique(b.faces[dst], return_inverse=True)
    coarse = fi.reshape(-1, 3)
    fine = fj.reshape(-1, 3)
    idx, weight = _operator(original, nodes, len(p), history["node_parents"])
    for first in range(0, len(fine), 32768):
        sl = slice(first, first + 32768)
        on_parent = idx[fine[sl], :, None] == coarse[parent[sl], None, None, :]
        if np.any((weight[fine[sl]] > 0) & ~on_parent.any(axis=-1)):
            raise ValueError("wall shape function crosses its parent triangle")
    q = p[original]
    delta = np.linalg.norm(np.sum(q[idx] * weight[:, :, None], axis=1) - x[nodes], axis=1).max()
    scale = np.ptp(q, axis=0).max()
    if (
        not np.isfinite(delta)
        or delta > 2e-12 * scale
        or not np.allclose(weight.sum(axis=1), 1, atol=1e-13, rtol=0)
    ):
        raise ValueError("nested wall does not reproduce its reference coordinates")
    regions = identify(p, t, r, a, tags, channels)
    labels = regions[a.owners[src]]
    history.update(
        source_wall_nodes=original,
        source_wall_boundary_ids=src,
        wall_nodes=nodes,
        wall_indices=idx,
        wall_weights=weight,
        wall_channels=labels[parent],
    )
    return dict(
        p=q,
        x=x[nodes],
        coarse=coarse,
        fine=fine,
        labels=labels,
        parent=parent,
        idx=idx,
        weight=weight,
        regions=regions,
    )


def _forces(size, faces, area, traction):
    f = np.zeros((size, 3))
    np.add.at(f, faces, traction[:, None, :] * area[:, None, None] / 3)
    return f


def _residual(p, x, u, v, coarse, fine, target, scale):
    origin = p.mean(axis=0)
    force = coarse.sum(axis=0) + fine.sum(axis=0)
    moment = np.cross(p - origin, coarse).sum(axis=0) + np.cross(x - origin, fine).sum(axis=0)
    work = float((u * coarse).sum() + (v * fine).sum())
    motion = float(np.max(np.abs(u)))
    span = float(np.ptp(p, axis=0).max())
    error = float(np.linalg.norm(coarse + target, axis=1).sum())
    tiny = np.finfo(float).tiny
    relative = max(
        np.linalg.norm(force) / max(tiny, scale),
        np.linalg.norm(moment) / max(tiny, scale * span),
        abs(work) / max(tiny, scale * motion),
        error / max(tiny, scale),
    )
    if (
        not np.isfinite([*force, *moment, work, error, scale, motion, span, relative]).all()
        or relative > 2e-10
    ):
        raise ValueError("nested wall load, moment, work or restriction imbalance")
    return dict(
        force_residual_N=force.tolist(),
        moment_residual_Nm=moment.tolist(),
        work_residual_J=work,
        restriction_residual_N=error,
        max_relative=float(relative),
    )


def transfer(operator, us, traction, history):
    """P1 displacement on the coarse wall, P0 surface force density on its faces."""
    p, x = operator["p"], operator["x"]
    a, b = operator["coarse"], operator["fine"]
    labels, parent = operator["labels"], operator["parent"]
    idx, weight = operator["idx"], operator["weight"]
    u = _fields(us, len(p), "source wall displacement")
    h = _fields(traction, len(a), "source wall traction")
    if u.shape[:-2] != h.shape[:-2]:
        raise ValueError("wall displacement and traction frame counts differ")
    old_area, new_area = _area(p, a), _area(x, b)
    patches = []
    for k in np.unique(labels):
        src = labels == k
        out = src[parent]
        patches.append((str(k), src, np.unique(a[src]), np.unique(b[out])))
    rows = []
    v = np.empty((*u.shape[:-2], len(x), 3))
    ff = np.empty_like(v)
    fs = np.zeros(u.shape, dtype=float)
    for dis, load, out, fine, solid in zip(
        *(field.reshape(-1, *field.shape[-2:]) for field in (u, h, v, ff, fs)), strict=True
    ):
        out[:] = np.einsum("ij,ijk->ik", weight, dis[idx])
        fine[:] = _forces(len(x), b, new_area, load[parent])
        np.add.at(solid, idx, -weight[:, :, None] * fine[:, None, :])
        target = _forces(len(p), a, old_area, load)
        frame = {}
        for name, mask, i, j in patches:
            scale = float(old_area[mask] @ np.linalg.norm(load[mask], axis=1))
            frame[name] = _residual(p[i], x[j], dis[i], out[j], solid[i], fine[j], target[i], scale)
        rows.append(frame)
    history.update(wall_displacement_m=v, wall_force_N=ff, source_reaction_N=fs)
    return rows
