"""Bounded common-prefix comparison for independently sampled polylines."""
from itertools import combinations

import numpy as np


def _at(curve, s):
    arc, points, _ = curve
    return np.stack([np.interp(s, arc, col) for col in points.T], axis=-1)


def _exit(a, b, tolerance):
    # At equal arc distance the difference is affine between consecutive
    # knots of the union. Its norm is convex on each such interval.
    end = min(a[0][-1], b[0][-1])
    s = np.union1d(a[0], b[0])
    s = s[s <= end]
    delta = (_at(a, s) - _at(b, s)) / tolerance
    length = np.linalg.norm(delta, axis=1)
    if not np.isfinite(length).all() or length[0] > 1:
        raise ValueError("centerline inlets exceed prefix tolerance")
    outside = np.flatnonzero(length > 1)
    if not len(outside):
        raise ValueError("unresolved outlet separation")
    i = outside[0]
    # Reject re-entry even when neither endpoint of a segment is close.
    start = delta[i:-1]
    step = delta[i+1:] - start
    square = np.sum(step*step, axis=1)
    t = np.divide(-np.sum(start*step, axis=1), square,
                  out=np.zeros_like(square), where=square > 0).clip(0, 1)
    if np.any(np.linalg.norm(start+t[:,None]*step, axis=1) <= 1):
        raise ValueError("centerline reconvergence after separation")
    low, high = 0., 1.
    for _ in range(48):
        mid = (low+high)/2
        if np.linalg.norm((1-mid)*delta[i-1]+mid*delta[i]) <= 1:
            low = mid
        else:
            high = mid
    exit_arc = float(s[i-1] + low*(s[i]-s[i-1]))
    # Also catch an identical downstream sample reached at unequal lengths.
    for point in a[1][a[0] > exit_arc]:
        if tuple(point) in b[2]:
            raise ValueError("centerline reconvergence at shared sample")
    for point in b[1][b[0] > exit_arc]:
        if tuple(point) in a[2]:
            raise ValueError("centerline reconvergence at shared sample")
    return exit_arc


def infer_prefixes(paths, tolerance, allow_multifurcation):
    """Group terminals by pairwise separation distance from the inlet."""
    tags = sorted(paths)
    if len(tags) > 128 or sum(map(len, paths.values()))*(len(tags)-1) > 4000000:
        raise ValueError("prefix comparison budget exceeded")
    curves = {}
    for tag, path in paths.items():
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        if (not np.isfinite(arc).all() or np.any(np.diff(arc) <= 0)
                or len(np.unique(path, axis=0)) != len(path)):
            raise ValueError("invalid or repeated centerline sample")
        curves[tag] = arc, path, set(map(tuple, path))
    split = {(a,b): _exit(curves[a], curves[b], tolerance)
             for a,b in combinations(tags, 2)}
    locations = {}

    def visit(group, depth):
        if depth > 64:
            raise ValueError("outlet tree too deep")
        if len(group) == 1:
            return group[0]
        first = min(split[pair] for pair in combinations(group, 2))
        if first <= tolerance:
            raise ValueError("no resolved common inlet segment")
        # Later separation must be an equivalence relation. Reject chains
        # where A stays with B and B with C but A already left C.
        limit = first + 2*tolerance
        groups = []
        for tag in group:
            same = [j for j, child in enumerate(groups)
                    if any(split[v,tag] > limit for v in child)]
            if not same:
                groups.append([tag])
            elif len(same) == 1 and all(split[v,tag] > limit for v in groups[same[0]]):
                groups[same[0]].append(tag)
            else:
                raise ValueError("ambiguous prefix groups")
        if len(groups) != 2 and not allow_multifurcation:
            raise ValueError("unresolved binary split or multifurcation")
        locations[tuple(group)] = np.mean([_at(curves[t], first) for t in group], axis=0)
        return tuple(visit(child, depth+1) for child in groups)

    return visit(tags, 0), locations
