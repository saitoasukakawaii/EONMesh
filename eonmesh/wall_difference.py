"""Compare wall traces on the same physical reference surface across FSI grids."""

from dataclasses import dataclass

import numpy as np

from .mortar import _common_refinement, _trace

QUANTITIES = ("TAWSS_Pa", "OSI", "displacement_m", "outlet_relative_pressure_Pa")


@dataclass(frozen=True)
class WallCycle:
    """P0 shear measures and time-resolved P1 fields in reference point order."""

    points: np.ndarray
    faces: np.ndarray
    tawss: np.ndarray
    osi: np.ndarray
    defined: np.ndarray
    time: np.ndarray
    displacement: np.ndarray
    pressure: np.ndarray

    def validated(self):
        trace = _trace(self.points, self.faces, "wall")
        nodes, faces = len(self.points), len(self.faces)
        if (
            self.time.ndim != 1
            or len(self.time) < 3
            or self.time.dtype.kind not in "fiu"
            or not np.isfinite(self.time).all()
            or not (np.diff(self.time.astype(float)) > 0).all()
        ):
            raise ValueError("invalid cycle times")
        for values, shape in (
            (self.tawss, (faces,)),
            (self.displacement, (len(self.time), nodes, 3)),
            (self.pressure, (len(self.time), nodes, 1)),
        ):
            if (
                values.shape != shape
                or values.dtype.kind not in "fiu"
                or not np.isfinite(values).all()
            ):
                raise ValueError("invalid cycle field")
        if (
            (self.tawss < 0).any()
            or self.defined.dtype.kind != "b"
            or not np.array_equal(self.defined, self.tawss > 0)
            or self.osi.shape != (faces,)
            or self.osi.dtype.kind != "f"
            or not np.array_equal(np.isnan(self.osi), ~self.defined)
            or (self.osi < 0).any()
            or (self.osi > 0.5).any()
        ):
            raise ValueError("invalid cycle shear or OSI support")
        return trace


def _overlay(first, second, max_pairs):
    """Return positive triangles with both parent IDs and barycentric maps."""
    left, right, weights, triangles = [], [], [], []

    def collect(i, j, _mass, areas, pieces):
        left.extend([i] * len(areas))
        right.extend([j] * len(areas))
        weights.append(areas)
        triangles.append(pieces)

    stats = _common_refinement(first, second, max_pairs, collect, opposite=False)
    i, j = np.asarray(left), np.asarray(right)
    area, bary = np.concatenate(weights), np.concatenate(triangles)
    if not np.isfinite(area).all() or (area <= 0).any():
        raise ValueError("invalid common wall area")
    # Fan triangulation can leave two copies of a clipped endpoint a few
    # ulps apart. Apply the same resolution floor as the polygon test and
    # recheck coverage using only the actual triangles that will be saved.
    floor = 128 * np.finfo(float).eps * np.minimum(first[3][i], second[3][j])
    keep = area >= floor
    if not keep.any():
        raise ValueError("unresolved common wall surface")
    stats.update(discarded_pieces=int((~keep).sum()), discarded_area_m2=float(area[~keep].sum()))
    i, j, area, bary = i[keep], j[keep], area[keep], bary[keep]
    a, b = bary[:, :, :3], bary[:, :, 3:]
    xyz = a @ first[2][i]
    other = b @ second[2][j]
    scale = max(np.ptp(t[0], axis=0).max() for t in (first, second))
    if (
        not np.isfinite(bary).all()
        or not np.isfinite(xyz).all()
        or not np.isfinite(other).all()
        or bary.min() < -1e-10
        or max(np.max(abs(m.sum(axis=2) - 1)) for m in (a, b)) > 1e-10
        or np.max(abs(xyz - other)) > 1e-9 * scale
    ):
        raise ValueError("inconsistent common wall coordinates")
    x, y, z = xyz.transpose(1, 0, 2)
    physical = np.linalg.norm(np.cross(y - x, z - x), axis=1) / 2
    if not np.isfinite(physical).all() or (physical <= 0).any():
        raise ValueError("degenerate common wall triangle")
    for ids, parent in ((i, first), (j, second)):
        for measure in (area, physical):
            recovered = np.bincount(ids, measure, minlength=len(parent[1]))
            err = float(np.max(abs(recovered / parent[3] - 1)))
            if err > 1e-9:
                raise ValueError("common wall triangle area differs")
            stats["max_face_coverage_error"] = max(err, stats["max_face_coverage_error"])
    stats.update(
        coarse_faces=len(first[1]),
        fine_faces=len(second[1]),
        triangles=len(area),
        area_m2=float(area.sum()),
        coarse_mean_face_area_mm2=float(first[3].mean() * 1e6),
        fine_mean_face_area_mm2=float(second[3].mean() * 1e6),
        # Complete bidirectional coverage implies at least one positive
        # partner per face. Equality on both sides gives a bijection.
        same_wall_partition=stats["overlapping_pairs"] == len(first[1]) == len(second[1]),
    )
    return xyz, i, j, area, a, b, stats


def _mean_square(v):
    """Area average of |v|² on a triangle with three P1 vertex values."""
    return ((v * v).sum(axis=(1, 2)) + (v.sum(axis=1) ** 2).sum(axis=1)) / 12


def _linear_error(coarse, fine, times, left, right, a, b):
    """Exact P1-in-space, piecewise-linear-in-time integral on each common face."""
    total = np.zeros(len(left))
    peak = np.zeros(len(left))
    previous = last = None
    for k, (u, v) in enumerate(zip(coarse, fine, strict=True)):
        delta = a @ u[left] - b @ v[right]
        current = _mean_square(delta)
        peak = np.maximum(peak, np.linalg.norm(delta, axis=2).max(axis=1))
        if previous is not None:
            # Integral of a linear segment squared, in a sum-of-squares form.
            total += (
                (times[k] - times[k - 1]) / 6 * (last + _mean_square(previous + delta) + current)
            )
        previous, last = delta, current
    return np.sqrt(total / (times[-1] - times[0])), peak


def _summary(area, valid, rms, peak, difference=None):
    a = area[valid]
    row = dict(
        valid_area_m2=float(a.sum()),
        valid_area_fraction=float(a.sum() / area.sum()),
        rms=None,
        maximum=None,
        worst_triangle=None,
    )
    if difference is not None:
        row.update(signed_mean=None, mean_absolute=None)
    if not len(a):
        return row
    if not np.isfinite(rms[valid]).all() or not np.isfinite(peak[valid]).all():
        raise ValueError("nonfinite wall difference")
    where = np.flatnonzero(valid)[np.argmax(peak[valid])]
    row.update(
        rms=float(np.sqrt(np.average(rms[valid] ** 2, weights=a))),
        maximum=float(peak[where]),
        worst_triangle=int(where),
    )
    if difference is not None:
        row.update(
            signed_mean=float(np.average(difference[valid], weights=a)),
            mean_absolute=float(np.average(abs(difference[valid]), weights=a)),
        )
    return row


def compare(coarse, fine, *, max_pairs=2_000_000):
    """Return geometry, scalar fields and statistics. Differences are coarse minus fine."""
    first, second = coarse.validated(), fine.validated()
    if not np.array_equal(coarse.time, fine.time):
        raise ValueError("wall samples must have identical physical times")
    xyz, i, j, area, a, b, stats = _overlay(first, second, max_pairs)
    both = coarse.defined[i] & fine.defined[j]
    all_faces = np.ones_like(both)
    fields = dict(
        area_m2=area,
        coarse_face=i,
        fine_face=j,
        coarse_OSI_defined=coarse.defined[i].astype(np.int32),
        fine_OSI_defined=fine.defined[j].astype(np.int32),
    )
    metrics = {}
    for name, u, v, valid in (
        ("TAWSS_Pa", coarse.tawss, fine.tawss, all_faces),
        ("OSI", coarse.osi, fine.osi, both),
    ):
        delta = np.where(valid, u[i].astype(float) - v[j], 0.0)
        fields[name + "_delta"] = delta
        metrics[name] = _summary(area, valid, abs(delta), abs(delta), delta)
    for name, u, v in (
        ("displacement_m", coarse.displacement, fine.displacement),
        ("outlet_relative_pressure_Pa", coarse.pressure, fine.pressure),
    ):
        rms, peak = _linear_error(u, v, coarse.time.astype(float), first[1][i], second[1][j], a, b)
        fields[name + "_rms"] = rms
        fields[name + "_maximum"] = peak
        metrics[name] = _summary(area, all_faces, rms, peak)
    stats.update(
        quantities=metrics,
        start_s=float(coarse.time[0]),
        end_s=float(coarse.time[-1]),
        samples=len(coarse.time),
    )
    return xyz, fields, stats
