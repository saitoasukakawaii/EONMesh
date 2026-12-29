"""Geometric conservation for moving Tet4 cells and instantaneous remeshes."""

import numpy as np

from .quality import _OUTWARD
from .schema import INTERFACE

_BATCH = 16384
_TOLERANCE = 5e-12


def _integrate(start, end, faces):
    """Integral of displacement dotted with oriented area along linear motion.

    Edge vectors vary affinely. Their cross product is a degree-two Bernstein
    polynomial. Each coefficient integrates to 1/3, with a further factor
    of 1/2 for triangle area. Integrate the linear trace via its centroid.
    """
    p, q = start[faces], end[faces]
    u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    a, b = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    mean_area = (np.cross(u, v) + np.cross(a, b) + np.cross(u + a, v + b)) / 12
    delta = (q - p).mean(axis=1)
    swept = np.einsum("ij,ij->i", mean_area, delta)
    # A long rigid translation may carry a large amount of volume in both
    # directions. The net change alone is not an appropriate roundoff scale.
    scale = np.sum(np.abs(delta), axis=1) * np.max(np.abs(mean_area), axis=1)
    return swept, scale


def _cells(start, end, cells, before, after):
    worst, max_scaled, max_abs = 0, -1.0, 0.0
    for i in range(0, len(cells), _BATCH):
        block = slice(i, i + _BATCH)
        faces = cells[block][:, _OUTWARD].reshape(-1, 3)
        swept, scale = _integrate(start, end, faces)
        change = after[block] - before[block]
        error = np.abs(swept.reshape(-1, 4).sum(axis=1) - change)
        unit = np.maximum.reduce([before[block], after[block], scale.reshape(-1, 4).sum(axis=1)])
        relative = error / unit
        if not np.isfinite(relative).all() or not np.isfinite(unit).all():
            raise ValueError("nonfinite swept cell volumes")
        local = int(relative.argmax())
        if relative[local] > max_scaled:
            worst, max_scaled = i + local, float(relative[local])
        max_abs = max(max_abs, float(error.max()))
    if max_scaled > _TOLERANCE:
        raise ValueError(f"swept volume mismatch for cell {worst}")
    return dict(
        worst_scaled_cell=worst, max_scaled_cell_error=max_scaled, max_cell_error_m3=max_abs
    )


def segment_balance(start, end, cells, before, final, groups, tags=None):
    """Check every cell and independently integrate each group's physical boundary.

    Inputs use SI coordinates. Faces in final point out of their owner. A
    shared interface contributes again with opposite orientation to the solid.
    Use persistent channel IDs or material IDs as the per-cell groups.
    """
    groups = np.asarray(groups)
    if (
        groups.shape != (len(cells),)
        or groups.dtype.kind not in "iu"
        or before.shape != groups.shape
        or final.volumes.shape != groups.shape
        or np.any(before <= 0)
        or np.any(final.volumes <= 0)
    ):
        raise ValueError("invalid swept volume groups or cell measures")
    tagged = tags is not None
    codes = np.asarray(tags) if tagged else np.zeros(len(final.faces), dtype=np.int32)
    if codes.shape != (len(final.faces),) or codes.dtype.kind not in "iu":
        raise ValueError("invalid swept volume face tags")
    result = _cells(start, end, cells, before, final.volumes)
    shared = final.neighbors >= 0
    labels = np.r_[groups[final.owners], groups[final.neighbors[shared]]]
    codes = np.r_[codes, np.full(int(shared.sum()), INTERFACE, dtype=codes.dtype)]
    flux = np.empty(len(final.faces))
    scales = np.empty_like(flux)
    for i in range(0, len(flux), _BATCH):
        block = slice(i, i + _BATCH)
        flux[block], scales[block] = _integrate(start, end, final.faces[block])
    flux = np.r_[flux, -flux[shared]]
    scales = np.r_[scales, scales[shared]]
    records = {}
    for k in np.unique(groups):
        domain = groups == k
        boundary = labels == k
        x, y = float(before[domain].sum()), float(final.volumes[domain].sum())
        change = float(flux[boundary].sum())
        error = abs(change - (y - x))
        scale = max(x, y, float(scales[boundary].sum()))
        if not np.isfinite([x, y, change, error, scale]).all() or error > _TOLERANCE * scale:
            raise ValueError(f"swept boundary volume mismatch for group {k}")
        row = dict(
            start_m3=x,
            end_m3=y,
            outward_swept_m3=change,
            error_m3=error,
            scaled_error=error / scale,
        )
        if tagged:
            row["patches_m3"] = {
                str(code): float(flux[boundary & (codes == code)].sum())
                for code in np.unique(codes[boundary])
            }
        records[str(k)] = row
    result["groups"] = records
    return result


def remesh_jump(before, old, after, new):
    """An instantaneous topology event must preserve each group's volume."""
    keys = np.unique(old)
    if not np.array_equal(keys, np.unique(new)):
        raise ValueError("volume group changed during remesh")
    result = {}
    for k in keys:
        x, y = float(before[old == k].sum()), float(after[new == k].sum())
        if not np.isfinite([x, y]).all() or min(x, y) <= 0 or abs(y - x) > 1e-11 * max(x, y):
            raise ValueError(f"remesh changed volume of group {k}")
        result[str(k)] = y - x
    return result
