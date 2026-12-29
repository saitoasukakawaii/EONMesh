"""Partition a closed crease-end fan into three contiguous advancing sectors."""

from itertools import combinations

import numpy as np


def _common_cap(normals, threshold):
    """Skip a split only with a unit vector inside *all* incident normal caps.

    Three equally spaced normals on a latitude can pass every pairwise
    test while their spherical circumradius still exceeds the requested angle.
    The smallest vector with N x >= threshold is a convex quadratic problem.
    If its length is at most one, normalizing it preserves every inequality.
    """
    if len(normals) <= 64 and (normals @ normals.T).min() < 2 * threshold**2 - 1 - 1e-12:
        return False

    def valid(x):
        length = np.linalg.norm(x)
        return length > 1e-14 and (normals @ (x / length)).min() >= threshold - 1e-12

    start = normals.mean(axis=0)
    if valid(start):
        return True
    from scipy.optimize import minimize

    result = minimize(
        lambda x: (0.5 * (x @ x), x),
        start,
        jac=True,
        constraints=dict(type="ineq", fun=lambda x: normals @ x - threshold, jac=lambda x: normals),
        method="SLSQP",
        options=dict(ftol=1e-13, maxiter=40),
    )
    return valid(result.x)


def _solve(normals, edges, cuts, groups, threshold, adjacent, travel):
    from scipy.optimize import minimize

    # Every patch must at least admit all pairs inside one spherical cap.
    patches = [normals[groups == i] for i in range(3)] + adjacent
    for n in patches:
        if (n @ n.T).min() < 2.0 * threshold**2 - 1.0 - 1e-10:
            return None
    v = -np.stack([n.mean(axis=0) for n in patches])
    size = np.linalg.norm(v, axis=1)
    if size.min() <= 1e-10:
        return None
    edge = edges[cuts]

    def margins(d):
        tip = d[:3]
        angles = np.concatenate([-n @ direction for n, direction in zip(patches, d, strict=True)])
        # An edge opening varies linearly with the height of its terminating
        # column. Constrain both ends of that interval as well as the cone.
        axis = np.cross(np.roll(tip, 1, axis=0), tip)
        separation = np.einsum("ij,ij->i", axis, edge)
        end = separation[1:] + travel * np.einsum("ij,ij->i", axis[1:], d[3:])
        return angles, np.r_[separation, end], -np.linalg.det(tip)

    def constraint(x):
        cosine, gap, vol = margins(x[:-1].reshape(5, 3))
        return np.r_[cosine - x[-1], gap - 0.05, vol - 0.02]

    def lengths(x):
        return np.sum(x[:-1].reshape(5, 3) ** 2, axis=1) - 1.0

    start = np.r_[(v / size[:, None]).ravel(), threshold]
    res = minimize(
        lambda x: -x[-1] + 0.01 * np.sum((x[9:-1] - start[9:-1]) ** 2),
        start,
        method="SLSQP",
        constraints=[dict(type="ineq", fun=constraint), dict(type="eq", fun=lengths)],
        options=dict(ftol=1e-11, maxiter=100),
    )
    if not res.success or not np.isfinite(res.x).all():
        return None
    d = res.x[:-1].reshape(5, 3)
    d /= np.linalg.norm(d, axis=1)[:, None]
    cosine, gap, vol = margins(d)
    if cosine.min() < threshold or gap.min() < 0.0499 or vol < 0.0199:
        return None
    # Keep a reserve above the requested normal alignment. Use the remaining
    # angular freedom to open slender tapers instead of adding small fan tets.
    target = threshold + 0.1 * (cosine.min() - threshold)

    def opening(x):
        angles, separation, volume = margins(x[:-1].reshape(5, 3))
        return np.r_[angles - target, separation - x[-1], volume - 0.02]

    follow = minimize(
        lambda x: -x[-1] + 0.01 * np.sum((x[9:-1] - start[9:-1]) ** 2),
        np.r_[d.ravel(), gap.min()],
        method="SLSQP",
        constraints=[dict(type="ineq", fun=opening), dict(type="eq", fun=lengths)],
        options=dict(ftol=1e-11, maxiter=100),
    )
    if follow.success and np.isfinite(follow.x).all():
        trial = follow.x[:-1].reshape(5, 3)
        trial /= np.linalg.norm(trial, axis=1)[:, None]
        angle, space, volume = margins(trial)
        if angle.min() >= threshold and space.min() > gap.min() and volume >= 0.0199:
            d = trial
            cosine = angle
    return float(cosine.min()), d


def sectors(p, wall, normals, sides, incident, corners, rim, angle, thickness):
    threshold = np.cos(np.deg2rad(angle))
    reserved = set(incident) | rim
    plans = {}
    incident_normals = {}
    for i, f in enumerate(wall.tolist()):
        for v in f:
            incident_normals.setdefault(v, []).append(i)
    tested = 0
    for u, ends in sorted(incident.items()):
        if len(ends) != 1 or u in rim:
            continue
        current = ends[0]
        neighbors = []
        faces = []
        for _ in range(len(corners[u])):
            i = sides[u, current]
            neighbors.append(current)
            faces.append(i)
            current = int(wall[i, (corners[u][i] - 1) % 3])
        if len(set(faces)) != len(faces) or current != ends[0]:
            raise ValueError("open or branched crease-end fan")
        n = normals[faces]
        if _common_cap(n, threshold):
            continue
        e = p[neighbors] - p[u]
        lengths = np.linalg.norm(e, axis=1)
        e = e / lengths[:, None]
        best = None
        for a, b in combinations([i for i, v in enumerate(neighbors) if v not in reserved], 2):
            tested += 1
            if tested > 20000:
                raise ValueError("too many crease-end sector candidates")
            cuts = [0, a, b]
            groups = np.searchsorted(cuts, np.arange(len(faces)), side="right") - 1
            ends = [neighbors[a], neighbors[b]]
            adjacent = [normals[incident_normals[v]] for v in ends]
            choice = _solve(
                n, e, cuts, groups, threshold, adjacent, thickness[ends] / lengths[[a, b]]
            )
            if choice is not None and (best is None or choice[0] > best[0] + 1.0e-9):
                best = choice[0], choice[1], groups, [neighbors[a], neighbors[b]]
        if best is None:
            continue
        _, directions, groups, extra = best
        reserved.update(extra)
        plans[u] = (faces, groups, directions, extra)
    return plans
