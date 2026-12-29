"""Continuous segment coverage of an analyzed linear Tet4 lumen."""
from fractions import Fraction

import numpy as np

from .config import FLUID
from .quality import _OUTWARD


def _boxes(low, high, ids):
    lo, hi = low[ids].min(axis=0), high[ids].max(axis=0)
    if len(ids) <= 16:
        return lo, hi, ids, ()
    axis = (hi-lo).argmax()
    mid = len(ids)//2
    order = ids[np.argpartition(low[ids, axis], mid)]
    children = (_boxes(low, high, order[:mid]), _boxes(low, high, order[mid:]))
    return lo, hi, None, children


def _candidates(tree, lo, hi, low, high):
    lower, upper, ids, children = tree
    if np.any(upper < lo) or np.any(lower > hi):
        return
    if children:
        for child in children:
            yield from _candidates(child, lo, hi, low, high)
    else:
        keep = np.all((low[ids] <= hi) & (high[ids] >= lo), axis=1)
        yield from ids[keep].tolist()


def _integer(point, scale):
    # Every finite binary64 denominator divides the maximum denominator.
    return tuple(n*(scale//d) for n,d in (float(v).as_integer_ratio() for v in point))


def _dot(normal, point):
    return sum(a*b for a,b in zip(normal, point))


def _planes(cell, vertices, boundary):
    for i, (a,b,c) in enumerate(cell[_OUTWARD].tolist()):
        origin = vertices[a]
        x,y,z = (q-p for p,q in zip(origin, vertices[b]))
        u,v,w = (q-p for p,q in zip(origin, vertices[c]))
        normal = (y*w-z*v, z*u-x*w, x*v-y*u)
        offset = _dot(normal, origin)
        if _dot(normal, vertices[cell[i]]) >= offset:
            raise ValueError("unresolved or inverted exact Tet4 orientation")
        yield normal, offset, boundary.get(tuple(sorted((a,b,c))))


def _intersection(planes, start, end):
    """Exact parameter interval and physical face contacts on a finite segment."""
    # Inside each outward face means offset - normal dot x >= 0.
    lo, hi = 0, 1
    physical = []
    for normal, offset, tag in planes:
        a = offset - _dot(normal, start)
        b = offset - _dot(normal, end)
        if a < 0 and b < 0:
            return None
        if a < 0:
            lo = max(lo, Fraction(a, a-b))
        if b < 0:
            hi = min(hi, Fraction(a, a-b))
        if lo > hi:
            return None
        if tag is not None:
            physical.append((tag, a, b))
    # Check only contacts inside the clipped face, including isolated
    # vertex touches and segments coplanar with the physical boundary.
    contacts = []
    for tag, a, b in physical:
        if not a and not b:
            contact_lo, contact_hi = lo, hi
        elif a == b:
            continue
        else:
            contact_lo = contact_hi = Fraction(a, a-b)
            if not lo <= contact_lo <= hi:
                continue
        contacts.append((tag, contact_lo, contact_hi))
    return lo, hi, contacts


def _clip(planes, start, end, start_tag, end_tag):
    hit = _intersection(planes, start, end)
    if hit is None:
        return None
    lo, hi, contacts = hit
    for tag, contact_lo, contact_hi in contacts:
        if contact_lo == contact_hi == 0 and tag == start_tag:
            continue
        if contact_lo == contact_hi == 1 and tag == end_tag:
            continue
        raise ValueError(f"centerline contacts physical boundary tag {tag}")
    return lo, hi


def audit_paths(points, cells, regions, boundary, paths):
    """Check every segment against region 10 before any refinement."""
    fluid = cells[regions == FLUID].astype(np.intp, copy=False)
    points = points.astype(float, copy=False)
    if not len(fluid) or sum(len(p)-1 for p in paths.values()) > 100000:
        raise ValueError("missing fluid or centerline segment budget exceeded")
    scale = max(float(v).as_integer_ratio()[1] for array in (points, *paths.values())
                for v in array.flat)
    vertices = [_integer(row, scale) for row in points]
    low, high = points[fluid].min(axis=1), points[fluid].max(axis=1)
    tree = _boxes(low, high, np.arange(len(fluid)))
    cache = {}
    tested = 0
    checked = {}
    for tag, path in paths.items():
        for k, (a,b) in enumerate(zip(path, path[1:])):
            context = f"outlet {tag} segment {k}"
            start, end = _integer(a, scale), _integer(b, scale)
            intervals = []
            for i in _candidates(tree, np.minimum(a,b), np.maximum(a,b), low, high):
                tested += 1
                if tested > 2000000:
                    raise ValueError("centerline clipping budget exceeded")
                if i not in cache:
                    cache[i] = tuple(_planes(fluid[i], vertices, boundary))
                try:
                    interval = _clip(cache[i], start, end, 1 if k == 0 else None,
                                     tag if k == len(path)-2 else None)
                except ValueError as exc:
                    raise ValueError(f"{context}: {exc}") from exc
                if interval is not None:
                    intervals.append(interval)
            covered = 0
            for lo, hi in sorted(intervals):
                if lo > covered:
                    break
                covered = max(covered, hi)
            if covered != 1:
                raise ValueError(f"{context}: gap in fluid Tet4 coverage")
        checked[str(tag)] = len(path)-1
    return dict(segments_by_outlet=checked, checked_segments=sum(checked.values()),
                candidate_pairs=tested, continuous_tet4_coverage=True)
