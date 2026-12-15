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
            if i == j or a in base or b in base:
                raise ValueError("transition requires two tetrahedra with one common apex")
            yield base, (a, b), (min(i, j), max(i, j)), tuple(sorted(diagonal))


def _check_plane(x):
    span = np.ptp(x, axis=0).max()
    if not np.isfinite(span) or span <= 0:
        raise ValueError("invalid transition scale")
    u, v, w = (x[1:] - x[0]) / span
    normal = np.cross(u, v)
    length = np.linalg.norm(normal)
    if not length or abs(normal @ w) > 1e-12 * length:
        raise ValueError("transition requires a planar quadrilateral")


def _cavity(p, cells, base):
    """Keep all six outward side triangles and cone them to a new point."""
    nodes, inverse = np.unique(cells, return_inverse=True)
    x = p[nodes]
    local = audit_transition(x, tets=inverse.reshape(-1, 4))
    sides = [tuple(nodes[list(face)]) for face, _, n in local["faces"]
             if n < 0 and not set(nodes[list(face)]).issubset(base)]
    if len(sides) != 6:
        raise ValueError("unexpected transition cavity boundary")
    center = x[0] + (x - x[0]).mean(axis=0)
    # The final positive Jacobian gates enforce visibility from the
    # center, including the pyramid base. Never flip a failed cone.
    return center, sides


def build_transitions(points, *, tets, wedges, tet_regions=None, rebuild=False):
    """Replace split prism interfaces in a connected Tet4/Wedge6 mesh.

    With no tet_regions, all tetrahedra are treated as one material. Output
    Source rows are zero-based. With rebuild=True, use the returned points
    (original rows followed by one center per different-apex cavity).
    New tetrahedra follow retained rows, six per rebuilt pyramid.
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
    if type(rebuild) is not bool:
        raise ValueError("rebuild must be boolean")
    lookup = {}
    if rebuild:
        for idx, row in enumerate(t.tolist()):
            lookup.setdefault(tuple(sorted(row)), []).append(idx)
    centers, cones, bridges, rebuilt = [], [], [], []
    keep = np.ones(len(t), dtype=bool)
    pyramids, sources = [], []
    removed = set()
    for base, (apex, other), pair, diagonal in _pairs(t, w):
        bridge = -1
        ids = list(pair)
        if apex != other:
            if not rebuild:
                raise ValueError("transition requires two tetrahedra with one common apex")
            matches = lookup.get(tuple(sorted((*diagonal, apex, other))), ())
            if len(matches) != 1:
                raise ValueError("expected a unique bridge tetrahedron")
            bridge = matches[0]
            ids.append(bridge)
        if not keep[ids].all() or diagonal in removed:
            raise ValueError("overlapping transition candidates")
        if regions is not None and np.any(regions[ids] != regions[ids[0]]):
            raise ValueError("transition crosses a material interface")
        _check_plane(p[list(base)])
        if bridge >= 0:
            center, sides = _cavity(p, t[ids], base)
            apex = len(p) + len(centers)
            centers.append(center)
            cones.extend((apex, *face) for face in sides)
            rebuilt.append(len(pyramids))
        keep[ids] = False
        removed.add(diagonal)
        pyramids.append((*base, apex))
        sources.append(pair)
        bridges.append(bridge)

    retained = t[keep]
    if centers:
        p = np.vstack((p, centers))
        retained = np.vstack((retained, np.asarray(cones, dtype=np.intp)))
    rebuilt = np.asarray(rebuilt, dtype=np.intp)
    bridges = np.asarray(bridges, dtype=np.intp)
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
        after = audit["volumes"][-len(y):].copy()
        if centers:
            before[rebuilt] += volumes[bridges[rebuilt]]
            new_volumes = audit["volumes"][keep.sum():len(retained)]
            after[rebuilt] += new_volumes.reshape(-1, 6).sum(axis=1)
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError("non-finite transition volume")
        if not np.allclose(before, after, rtol=1e-10, atol=0):
            raise ValueError("transition changed local volume")
    result = dict(tets=retained, wedges=w.copy(), pyramids=y,
                  retained_tet_ids=np.flatnonzero(keep), pyramid_sources=pairs,
                  audit=audit)
    if rebuild:
        result.update(points=p.copy(), bridge_ids=bridges, rebuilt_pyramid_ids=rebuilt)
    if regions is not None:
        extra = np.repeat(regions[bridges[rebuilt]], 6)
        result.update(tet_regions=np.concatenate((regions[keep], extra)),
                      pyramid_regions=regions[pairs[:, 0]])
    return result
