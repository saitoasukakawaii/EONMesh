"""Coalesce compatible Tet4 pairs against planar Wedge6 sides."""
from itertools import combinations

import numpy as np

from .mixed_transition import _cells, _cycle, audit_transition
from .quality import _metrics, _OUTWARD
from .wedge_quality import _QUAD


def _pairs(tets, wedges):
    # Index outward triangles with the opposite vertex, even for interior
    # faces. Multiple owners of an interface half must never be hidden.
    triangles = {}
    for i, tet in enumerate(tets.tolist()):
        for apex, local in zip(tet, _OUTWARD):
            face = tuple(tet[j] for j in local)
            triangles.setdefault(tuple(sorted(face)), []).append((i, apex, face))

    for wedge in wedges.tolist():
        for local in _QUAD:
            base = _cycle(tuple(wedge[j] for j in local))
            halves = []
            for tri in combinations(base, 3):
                hits = triangles.get(tuple(sorted(tri)), ())
                if hits:
                    if len(hits) != 1 or _cycle(hits[0][2][::-1]) != _cycle(tri):
                        raise ValueError("ambiguous or misoriented transition half")
                    halves.append(hits[0])
            if not halves:
                continue
            if len(halves) != 2:
                raise ValueError("incomplete or ambiguous split quadrilateral")
            (i, a, first), (j, b, second) = halves
            diagonal = set(first).intersection(second)
            if diagonal not in (set(base[::2]), set(base[1::2])):
                raise ValueError("transition halves must share a base diagonal")
            if i == j or a != b or a in base:
                raise ValueError("transition requires two tetrahedra with one common apex")
            yield base, a, (min(i, j), max(i, j)), tuple(sorted(diagonal))


def _check_plane(x):
    span = np.ptp(x, axis=0).max()
    if not np.isfinite(span) or span <= 0:
        raise ValueError("invalid transition scale")
    u, v, w = (x[1:] - x[0]) / span
    normal = np.cross(u, v)
    length = np.linalg.norm(normal)
    if not length or abs(normal @ w) > 1e-12 * length:
        raise ValueError("transition requires a planar quadrilateral")


def build_transitions(points, *, tets, wedges, tet_regions=None):
    """Replace split prism interfaces in a connected Tet4/Wedge6 mesh.

    With no tet_regions, all tetrahedra are treated as one material. Output
    IDs refer to the unchanged point array. Source rows are zero-based.
    A valid mesh without split interfaces returns an empty pyramid block.
    No partial result is returned when a candidate fails.
    """
    p = np.asarray(points)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all()):
        raise ValueError("invalid transition coordinates")
    p = p.astype(float, copy=False)
    t = _cells(tets, 4, len(p))
    w = _cells(wedges, 6, len(p))
    if not len(t) or not len(w) or len(t) + len(w) > 50000:
        raise ValueError("expected both Tet4 and Wedge6 within 50000 cells")
    regions = None if tet_regions is None else np.asarray(tet_regions)
    if regions is not None and (regions.shape != (len(t),) or regions.dtype.kind not in "iu"):
        raise ValueError("invalid tetrahedron region IDs")

    volumes, _ = _metrics(p, t)
    keep = np.ones(len(t), dtype=bool)
    pyramids, sources = [], []
    removed = set()
    for base, apex, pair, diagonal in _pairs(t, w):
        i, j = pair
        if not keep[i] or not keep[j] or diagonal in removed:
            raise ValueError("overlapping transition candidates")
        if regions is not None and regions[i] != regions[j]:
            raise ValueError("transition crosses a material interface")
        _check_plane(p[list(base)])
        keep[i] = keep[j] = False
        removed.add(diagonal)
        pyramids.append((*base, apex))
        sources.append(pair)

    retained = t[keep]
    y = np.asarray(pyramids, dtype=np.intp).reshape(-1, 5)
    pairs = np.asarray(sources, dtype=np.intp).reshape(-1, 2)
    audit = audit_transition(p, tets=retained, wedges=w, pyramids=y)
    if len(y):
        # A deleted diagonal must not survive as an edge elsewhere.
        for face, _, _ in audit["faces"]:
            for a, b in zip(face, face[1:] + face[:1]):
                if (min(a, b), max(a, b)) in removed:
                    raise ValueError("transition diagonal still used by another cell")
        before = volumes[pairs].sum(axis=1)
        after = audit["volumes"][-len(y):]
        if not np.allclose(before, after, rtol=1e-10, atol=0):
            raise ValueError("transition changed local volume")
    result = dict(tets=retained, wedges=w.copy(), pyramids=y,
                  retained_tet_ids=np.flatnonzero(keep), pyramid_sources=pairs,
                  audit=audit)
    if regions is not None:
        result.update(tet_regions=regions[keep], pyramid_regions=regions[pairs[:, 0]])
    return result
