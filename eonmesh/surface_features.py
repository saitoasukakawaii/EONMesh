"""Triangulated surface feature extraction, without altering CAD geometry."""
import numpy as np

from .config import number


def classify(points, faces, tags, *, sharp_angle_deg=30., corner_angle_deg=30.):
    """Return feature edges and protected vertices in original zero-based IDs.

    Open edges, patch seams and sharp normal changes are protected.
    Feature graph vertices with degree != 2 or a sharp change in tangent
    direction are classified as corners. This is a discrete surface
    classification, not an OCC CAD-curve or self-intersection certificate.
    """
    p, f, t = map(np.asarray, (points, faces, tags))
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or f.ndim != 2 or f.shape[1] != 3
            or not len(f) or f.dtype.kind not in "iu" or f.min() < 0
            or f.max() >= len(p) or t.shape != (len(f),) or t.dtype.kind not in "iu"
            or np.any(t <= 0)):
        raise ValueError("invalid tagged triangle surface")
    sharp = number(sharp_angle_deg, "sharp angle")
    corner = number(corner_angle_deg, "corner angle")
    if sharp >= 180 or corner >= 180:
        raise ValueError("feature angles must be below 180 degrees")
    f = f.astype(np.intp, copy=False)
    canon = np.sort(f, axis=1)
    if np.any(canon[:, 1:] == canon[:, :-1]) or len(np.unique(canon, axis=0)) != len(f):
        raise ValueError("duplicate or degenerate triangle")
    p = p.astype(float, copy=False)
    x = p[f]
    e = x[:, 1:]-x[:, :1]
    scale = np.max(np.abs(e), axis=(1, 2))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("invalid triangle scale")
    e /= scale[:, None, None]
    n = np.cross(e[:, 0], e[:, 1])
    norm = np.linalg.norm(n, axis=1)
    if not np.isfinite(norm).all() or np.any(norm <= 32*np.finfo(float).eps):
        raise ValueError("unresolved surface triangle normal")
    n /= norm[:, None]
    raw = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    keys = np.sort(raw, axis=1)
    order = np.lexsort(keys.T[::-1])
    sorted_edges = keys[order]
    match = np.all(sorted_edges[1:] == sorted_edges[:-1], axis=1)
    if np.any(match[:-1]&match[1:]):
        raise ValueError("nonmanifold surface edge")
    open_edges = sorted_edges[~(np.r_[False, match]|np.r_[match, False])]
    a, b = order[:-1][match], order[1:][match]
    if not np.array_equal(raw[a], raw[b, ::-1]):
        raise ValueError("inconsistent surface edge orientation")
    seam = t[a//3] != t[b//3]
    u, v = n[a//3], n[b//3]
    turn = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1),
                                np.einsum("ij,ij->i", u, v)))
    seam_edges = keys[a[seam]]
    sharp_edges = keys[a[turn >= sharp]]
    features = np.unique(np.vstack((open_edges, seam_edges, sharp_edges)), axis=0)
    vertices = np.unique(features)
    adj = {}
    for i, j in features.tolist():
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    corners = []
    for node in vertices.tolist():
        nbr = adj[node]
        if len(nbr) != 2:
            corners.append(node)
            continue
        d = p[nbr]-p[node]
        d /= np.max(np.abs(d), axis=1)[:, None]
        d /= np.linalg.norm(d, axis=1)[:, None]
        # A straight feature has oppositely directed incident tangents.
        bend = np.degrees(np.arctan2(np.linalg.norm(np.cross(d[0], d[1])),
                                    -np.dot(d[0], d[1])))
        if bend >= corner:
            corners.append(node)
    return dict(open_edges=open_edges, seam_edges=seam_edges,
                sharp_edges=sharp_edges, feature_edges=features,
                protected_nodes=vertices, corner_nodes=np.asarray(corners, dtype=np.intp))
