"""Scale-normalized, bounded-memory Tet4 dihedral quality (geometry only)."""
import numpy as np

from .quality import _OUTWARD

_PAIRS = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
_BLOCK = 32768


def dihedral_angles(points, cells):
    """Six interior angles in degrees, ordered by pairs of opposite faces.

    Use local coordinate scaling and atan2 rather than arccos, retaining
    resolution near 0 and 180 degrees. Accept only positive Tet4 cells.
    The result allocation is O(number of cells); geometry temporaries are
    bounded. This is not a global intersection or manifold check.
    """
    p, t = np.asarray(points), np.asarray(cells)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or t.ndim != 2 or t.shape[1] != 4
            or t.dtype.kind not in "iu" or not len(t)
            or t.min() < 0 or t.max() >= len(p)):
        raise ValueError("invalid Tet4 angle geometry")
    p = p.astype(float, copy=False)
    result = np.empty((len(t), 6))
    for start in range(0, len(t), _BLOCK):
        stop = min(start+_BLOCK, len(t))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x = p[t[start:stop]]
            x = x-x[:, :1]
            scale = np.max(np.abs(x), axis=(1, 2))
            if not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("invalid Tet4 angle scale")
            x /= scale[:, None, None]
            det = np.einsum("ei,ei->e", x[:, 1], np.cross(x[:, 2], x[:, 3]))
            if not np.isfinite(det).all() or np.any(det <= 0):
                raise ValueError("nonpositive Tet4 angle volume")
            f = x[:, _OUTWARD]
            n = np.cross(f[:, :, 1]-f[:, :, 0], f[:, :, 2]-f[:, :, 0])
            # Rescale each normal separately before normalization to avoid
            # underflow when an edge/face is much shorter than other edges.
            ns = np.max(np.abs(n), axis=2)
            if not np.isfinite(ns).all() or np.any(ns <= 0):
                raise ValueError("invalid tetrahedral face normal")
            n /= ns[:, :, None]
            n /= np.linalg.norm(n, axis=2)[:, :, None]
            a, b = n[:, _PAIRS[:, 0]], n[:, _PAIRS[:, 1]]
            # atan2 preserves the small supplement of an obtuse angle.
            sine = np.linalg.norm(np.cross(a, b), axis=2)
            cosine = -np.einsum("eai,eai->ea", a, b)
            angle = np.degrees(np.arctan2(sine, cosine))
            if not np.isfinite(angle).all() or np.any(angle <= 0) or np.any(angle >= 180):
                raise ValueError("unresolved Tet4 dihedral angle")
        result[start:stop] = angle
    return result


def angle_margin(points, cells):
    """Per-cell distance in degrees from either singular angular limit."""
    angles = dihedral_angles(points, cells)
    return np.minimum(angles.min(axis=1), 180.-angles.max(axis=1))
