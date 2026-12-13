"""Geometric quality and oriented boundary extraction for conforming tetrahedra."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Analysis:
    """Per-cell metrics and oriented triangles, with zero-based cell indices.

    Each face points away from its owner. Exterior faces have neighbor -1.
    At an interface, the region with the smaller ID owns the face.
    """

    report: dict
    mean_ratio: np.ndarray
    volumes: np.ndarray
    faces: np.ndarray
    owners: np.ndarray
    neighbors: np.ndarray


# Oriented boundary of a positively oriented simplex, in opposite vertex order.
_OUTWARD = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


def _group_rows(rows):
    """Return lexicographic order and equalities between consecutive rows."""
    order = np.lexsort(rows.T[::-1])
    ordered = rows[order]
    return order, np.all(ordered[:-1] == ordered[1:], axis=1)


def _validate(points, tets, regions):
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or points.dtype.kind not in "iuf"
        or not np.isfinite(points).all()
    ):
        raise ValueError("points must be a nonempty finite real array of shape (N, 3)")
    if tets.ndim != 2 or tets.shape[1] != 4 or not len(tets) or tets.dtype.kind not in "iu":
        raise ValueError("tets must be a nonempty integer array of shape (M, 4)")
    if regions.shape != (len(tets),) or regions.dtype.kind not in "iu" or regions.min() < 1:
        raise ValueError("regions must contain one positive integer per tetrahedron")
    if tets.min() < 0 or tets.max() >= len(points):
        raise ValueError("tetrahedron vertex index out of range")
    canonical = np.sort(tets, axis=1)
    if np.any(canonical[:, :-1] == canonical[:, 1:]):
        raise ValueError("repeated vertex index within a tetrahedron")
    if np.any(_group_rows(canonical)[1]):
        raise ValueError("duplicate tetrahedron")
    used = np.zeros(len(points), dtype=bool)
    used[tets] = True
    if not used.all():
        raise ValueError(f"found {int((~used).sum())} orphan points")
    if np.any(_group_rows(points)[1]):
        raise ValueError("duplicate point coordinates")


def _metrics_block(points, tets):
    a, b, c, d = points[tets.T]
    u, v, w = b - a, c - a, d - a
    det = np.einsum("ij,ij->i", u, np.cross(v, w))
    if np.any(det < 0):
        raise ValueError(f"inverted tetrahedron at index {det.argmin()}")
    edge_sum = np.zeros(len(tets))
    for edge in (u, v, w, c - b, d - c, b - d):
        edge_sum += np.einsum("ij,ij->i", edge, edge)

    # Scale the round-off floor with the cube of the local RMS edge length.
    floor = 32 * np.finfo(float).eps * (edge_sum / 6) ** 1.5
    volumes = det / 6
    degenerate = (det <= floor) | (volumes == 0)
    if np.any(degenerate):
        raise ValueError(f"degenerate tetrahedron at index {degenerate.argmax()}")
    # Mean ratio 12 * (3V)^(2/3) / sum(edge lengths squared) is 1 for a regular tet.
    ratios = 12 * np.cbrt(det / 2) ** 2 / edge_sum
    ratios[ratios >= 1 - 8 * np.finfo(float).eps] = 1
    if not np.isfinite(volumes).all() or not np.isfinite(ratios).all():
        raise ValueError("non-finite tetrahedron metrics")
    return volumes, ratios


_METRIC_BLOCK = 131072


def _metrics(points, tets):
    """Bound geometry temporaries while preserving original cell order."""
    if len(tets) <= _METRIC_BLOCK:
        return _metrics_block(points, tets)
    volumes = np.empty(len(tets))
    ratios = np.empty(len(tets))
    for begin in range(0, len(tets), _METRIC_BLOCK):
        end = min(begin + _METRIC_BLOCK, len(tets))
        try:
            volumes[begin:end], ratios[begin:end] = _metrics_block(points, tets[begin:end])
        except ValueError as exc:
            raise ValueError(f"tetrahedron block starting at {begin}: {exc}") from exc
    return volumes, ratios


def _boundary(tets, regions):
    faces = tets[:, _OUTWARD].reshape(-1, 3)
    order, paired = _group_rows(np.sort(faces, axis=1))
    if np.any(paired[1:] & paired[:-1]):
        raise ValueError("non-manifold face shared by more than two tetrahedra")
    left = order[:-1][paired]
    right = order[1:][paired]
    # A cyclic permutation preserves orientation. Incident tets must give each
    # common triangle opposite orientations even within a single region.
    a, b, c = faces.T
    parity = (a > b) ^ (b > c) ^ (a > c)
    if np.any(parity[left] == parity[right]):
        raise ValueError("inconsistent orientation across a shared face")

    exterior = order[~(np.r_[False, paired] | np.r_[paired, False])]
    interface = regions[left // 4] != regions[right // 4]
    left, right = left[interface], right[interface]
    left_owns = regions[left // 4] < regions[right // 4]
    selected = np.concatenate((exterior, np.where(left_owns, left, right)))
    neighbors = np.full(len(selected), -1, dtype=np.intp)
    neighbors[len(exterior) :] = np.where(left_owns, right, left) // 4
    return faces[selected], selected // 4, neighbors


def _stats(volumes, ratios):
    p05, median = np.percentile(ratios, [5, 50])
    return {
        "tetrahedra": len(volumes),
        "volume": {
            "min": float(volumes.min()),
            "max": float(volumes.max()),
            "sum": float(volumes.sum()),
        },
        "mean_ratio": {
            "min": float(ratios.min()),
            "p05": float(p05),
            "median": float(median),
            "mean": float(ratios.mean()),
            "max": float(ratios.max()),
        },
    }


def analyze(points, tets, regions, *, min_mean_ratio=0.0):
    """Validate a linear tetrahedral mesh and return an Analysis.

    The mean-ratio limit applies to every cell. Connectivity checks are local
    to shared vertices and faces, and do not detect general self-intersections.
    """
    if (
        isinstance(min_mean_ratio, bool)
        or not isinstance(min_mean_ratio, Real)
        or not 0 <= min_mean_ratio <= 1
    ):
        raise ValueError("min_mean_ratio must be a finite number in [0, 1]")
    points, tets, regions = map(np.asarray, (points, tets, regions))
    if points.dtype.kind in "iuf":
        points = points.astype(np.float64, copy=False)
    _validate(points, tets, regions)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            volumes, ratios = _metrics(points, tets)
            if ratios.min() < min_mean_ratio:
                raise ValueError(
                    f"tetrahedron {ratios.argmin()} mean ratio {ratios.min():.8g} "
                    f"is below min_mean_ratio {min_mean_ratio}"
                )
            faces, owners, neighbors = _boundary(tets, regions)
            report = _stats(volumes, ratios)
            report["points"] = len(points)
            report["exterior_faces"] = int((neighbors == -1).sum())
            report["interface_faces"] = len(faces) - report["exterior_faces"]
            report["regions"] = {}
            for region in np.unique(regions):
                mask = regions == region
                report["regions"][str(region)] = _stats(volumes[mask], ratios[mask])
    except FloatingPointError as exc:
        raise ValueError("tetrahedron metrics outside floating-point range") from exc
    return Analysis(report, ratios, volumes, faces, owners, neighbors)
