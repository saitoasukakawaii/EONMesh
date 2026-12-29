"""Constrained triangle remeshing after shared edge refinement, before either volume.

All displacements project onto the *input* wall. Labeled seams, cap triangles,
user landmarks and tagged creases stay fixed. Every committed batch passes a
two-way surface distance bound and an exact surface contact check.
"""

from typing import NamedTuple

import numpy as np

from . import surface_distance
from .collision import check_intersections
from .schema import WALL, keys, number, vector
from .surface_features import classify
from .surface_prep import _orient
from .surface_size import _grade, _proximity, _triangle_scores, _wall_midpoints


def settings(cfg):
    keys(
        cfg,
        ("max_deviation",),
        (
            "passes",
            "collapse_below",
            "feature_angle_deg",
            "max_normal_deg",
            "max_volume_change",
            "relaxation",
            "protect",
            "flip",
            "min_operations",
            "distance_bound",
            "local_retries",
        ),
    )
    control = dict(
        passes=4,
        collapse_below=0.42,
        feature_angle_deg=45.0,
        max_normal_deg=25.0,
        max_volume_change=0.01,
        relaxation=0.5,
        protect=[],
        flip=True,
        min_operations=0,
    )
    control.update(cfg)
    control["distance_bound"] = surface_distance.settings(cfg.get("distance_bound", {}))
    control.setdefault(
        "local_retries", 6 if "max_match_angle_deg" in control["distance_bound"] else 0
    )
    if type(control["local_retries"]) is not int or not 0 <= control["local_retries"] <= 16:
        raise ValueError("invalid surface remeshing local_retries")
    for k in (
        "collapse_below",
        "feature_angle_deg",
        "max_normal_deg",
        "max_volume_change",
        "relaxation",
        "max_deviation",
    ):
        control[k] = number(control[k], k, positive=False)
    if (
        type(control["passes"]) is not int
        or not 1 <= control["passes"] <= 20
        or type(control["flip"]) is not bool
        or type(control["min_operations"]) is not int
        or control["min_operations"] < 0
        or not 0 <= control["collapse_below"] < 1
        or not 0 < control["feature_angle_deg"] < 180
        or not 0 < control["max_normal_deg"] < 90
        or not 0 <= control["max_volume_change"] < 1
        or not 0 <= control["relaxation"] <= 1
        or control["max_deviation"] < 0
        or not isinstance(control["protect"], list)
        or len(control["protect"]) > 256
    ):
        raise ValueError("invalid surface remeshing controls")
    for sphere in control["protect"]:
        keys(sphere, ("center", "radius"))
        vector(sphere["center"], "center")
        number(sphere["radius"], "radius")
    return control


def _geom(x):
    a, b, c = x.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    d = np.linalg.norm(n, axis=1)
    area = np.sum((a - b) ** 2 + (b - c) ** 2 + (a - c) ** 2, axis=1)
    quality = np.divide(2 * np.sqrt(3) * d, area, out=np.zeros_like(d), where=area > 0)
    return n / np.maximum(d[:, None], np.finfo(float).tiny), quality


def _volume(p, f):
    a, b, c = (p - p[0])[f.T]
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def _edges(f):
    edges = np.column_stack((f.ravel(), f[:, [1, 2, 0]].ravel()))
    return edges[edges[:, 0] < edges[:, 1]]


class Reference:
    """Nearest wall queries, including interior samples on both triangulations."""

    def __init__(self, p, f):
        import igl

        self.p = np.ascontiguousarray(p, dtype=float)
        self.f = np.ascontiguousarray(f, dtype=np.int64)
        if not self.f.size:
            raise ValueError("surface remeshing requires wall triangles")
        if (
            self.p.ndim != 2
            or self.p.shape[1] != 3
            or not np.isfinite(self.p).all()
            or self.f.ndim != 2
            or self.f.shape[1] != 3
            or np.asarray(f).dtype.kind not in "iu"
            or self.f.min() < 0
            or self.f.max() >= len(self.p)
        ):
            raise ValueError("invalid surface reference triangles")
        self.n, quality = _geom(self.p[self.f])
        if not np.all(quality > 0) or not np.isfinite(self.n).all():
            raise ValueError("degenerate surface reference triangles")
        self.tree = igl.AABB()
        self.tree.init(self.p, self.f)

    def local(self, origin, span):
        return Reference((self.p - origin) / span, self.f)

    def query(self, x):
        d, i, q = self.tree.squared_distance(self.p, self.f, np.ascontiguousarray(x, dtype=float))
        if np.any(i < 0) or not np.isfinite(d).all() or not np.isfinite(q).all():
            raise ValueError("unresolved surface projection")
        return np.sqrt(np.maximum(d, 0)), i, q

    def directed(self, target):
        dist = angle = 0.0
        for start in range(0, len(self.f), 8192):
            part = self.f[start : start + 8192]
            x = self.p[part]
            d, i, _ = target.query(x.mean(axis=1))
            dot = np.einsum("ij,ij->i", self.n[start : start + len(part)], target.n[i])
            angle = max(angle, float(np.degrees(np.arccos(np.clip(dot.min(), -1, 1)))))
            # In each batch cover all three mid-edges so open wall rims are included.
            probes = np.vstack(
                (self.p[np.unique(part)], ((x + np.roll(x, 1, axis=1)) * 0.5).reshape(-1, 3))
            )
            dist = max(dist, float(d.max()), float(target.query(probes)[0].max()))
        return dict(distance=dist, normal_angle_deg=angle)


class _Mesh(NamedTuple):
    p: np.ndarray
    f: np.ndarray
    t: np.ndarray
    h: np.ndarray
    locked: np.ndarray


def _collapse(mesh, cfg, ref):
    p, f, t, h, protected = mesh
    edges = _edges(f)
    length = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
    relative = length / h[edges].min(axis=1)
    short = np.flatnonzero((relative < cfg["collapse_below"]) & ~protected[edges].all(axis=1))
    if not len(short):
        return
    incident = [set() for _ in p]
    for i, (a, b, c) in enumerate(f.tolist()):
        for u in (a, b, c):
            incident[u].add(i)
    normals, quality = _geom(p[f])
    cos = np.cos(np.radians(cfg["max_normal_deg"]))
    used = set()
    for j in short[np.argsort(relative[short], kind="stable")]:
        u, v = map(int, edges[j])
        if u in used or v in used:
            continue
        common = incident[u] & incident[v]
        star = np.array(sorted(incident[u] | incident[v]))
        vertices = set(f[star].ravel().tolist())
        if len(common) != 2 or used & vertices or np.any(t[star] != WALL):
            continue
        # Link condition and the tetrahedral-shell exception.
        link_a = set(f[sorted(incident[u])].ravel()) - {u, v}
        link_b = set(f[sorted(incident[v])].ravel()) - {u, v}
        if len(link_a & link_b) != 2 or len(vertices) < 5:
            continue
        remaining = np.array(sorted(set(star) - common))
        best = None
        floor = quality[star].min()
        for remove, keep in ((u, v), (v, u)):
            if protected[remove]:
                continue
            new = f[remaining].copy()
            new[new == remove] = keep
            other = np.array(sorted(vertices - {u, v}))
            dist = np.linalg.norm(p[other] - p[keep], axis=1)
            if np.any(dist > np.minimum(h[other], min(h[u], h[v])) * (1 + 1.0e-12)):
                continue
            n, q = _geom(p[new])
            if (
                q.min() <= floor + 1.0e-10
                or (best is not None and q.min() <= best[0])
                or np.any((n * normals[remaining]).sum(axis=1) < cos)
            ):
                continue
            best = (q.min(), remove, keep)
        if best is not None:
            used.update(vertices)
            yield best[1:]


def _flips(mesh, cfg, ref):
    p, f, t, h, protected = mesh
    adj = {}
    for i, (a, b, c) in enumerate(f.tolist()):
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            adj[u, v] = (i, w)
    items = []
    for (u, v), (i, a) in adj.items():
        if u >= v or protected[u] or protected[v]:
            continue
        j, b = adj[v, u]
        if t[i] == WALL and t[j] == WALL and (a, b) not in adj and a != b:
            items.append((u, v, i, j, a, b))
    if not items:
        return
    u, v, i, j, a, b = np.asarray(items).T
    q1, q2 = np.stack((a, u, b), axis=1), np.stack((a, b, v), axis=1)
    old_n, old_q = _geom(p[f])
    n1, r1 = _geom(p[q1])
    n2, r2 = _geom(p[q2])
    gain = np.minimum(r1, r2) - np.minimum(old_q[i], old_q[j])
    good = (gain > 1.0e-10) & (
        np.linalg.norm(p[a] - p[b], axis=1) <= np.minimum(h[a], h[b]) * (1 + 1.0e-12)
    )
    for n in (n1, n2):
        for o in (i, j):
            good &= np.einsum("ij,ij->i", n, old_n[o]) >= np.cos(np.radians(cfg["max_normal_deg"]))
    indices = np.flatnonzero(good)
    if not len(indices):
        return
    mid = (p[a[indices]] + p[b[indices]]) * 0.5
    valid = ref.query(mid)[0] <= cfg["max_deviation"] + np.ptp(p, axis=0).max() * 1.0e-12
    indices = indices[valid]
    used = set()
    for k in indices[np.argsort(-gain[indices], kind="stable")]:
        patch = (a[k], b[k], u[k], v[k])
        if used.isdisjoint(patch):
            used.update(patch)
            yield i[k], j[k], q1[k], q2[k]


def _smooth(mesh, cfg, ref):
    p, f, t, h, protected = mesh
    movable = np.flatnonzero(~protected)
    if not len(movable):
        return
    adj = [[] for _ in p]
    for i, (u, v, w) in enumerate(f.tolist()):
        for a in (u, v, w):
            adj[a].append(i)
    u, v = f.ravel(), f[:, [1, 2, 0]].ravel()
    mean = np.zeros_like(p)
    np.add.at(mean, u, p[v] - p[u])
    mean /= np.bincount(u)[:, None]
    normals, quality = _geom(p[f])
    area_normals = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n = np.zeros_like(p)
    np.add.at(n, u, np.repeat(area_normals, 3, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1.0e-100)
    tangent = mean - n * np.sum(mean * n, axis=1)[:, None]
    target = p.copy()
    target[movable] = ref.query(p[movable] + cfg["relaxation"] * tangent[movable])[2]
    # Independent one-vertex trials, using old coordinates everywhere else.
    gain = np.zeros(len(p))
    cos = np.cos(np.radians(cfg["max_normal_deg"]))
    q0 = np.full(len(p), np.inf)
    q1 = np.full(len(p), np.inf)
    for j in range(3):
        y = p[f]
        y[:, j] = target[f[:, j]]
        new_n, q = _geom(y)
        ok = (new_n * normals).sum(axis=1) >= cos
        for k in ((j + 1) % 3, (j + 2) % 3):
            ok &= np.linalg.norm(y[:, j] - y[:, k], axis=1) <= np.minimum(
                h[f[:, j]], h[f[:, k]]
            ) * (1 + 1.0e-12)
        np.minimum.at(q0, f[:, j], quality)
        np.minimum.at(q1, f[:, j], np.where(ok, q, 0.0))
    gain[movable] = q1[movable] - q0[movable]
    used = set()
    ids = np.flatnonzero(gain > 1.0e-10)
    for i in ids[np.argsort(-gain[ids], kind="stable")]:
        if used.isdisjoint(adj[i]):
            used.update(adj[i])
            yield i, target[i]


def _apply(mesh, name, batch):
    p, f, t, h, locked = mesh
    if name == "collapsed":
        mapping = np.arange(len(p))
        h = h.copy()
        for remove, keep in batch:
            mapping[remove] = keep
            h[keep] = min(h[remove], h[keep])
        f = mapping[f]
        valid = ~np.any(f == f[:, [1, 2, 0]], axis=1)
        ids, inv = np.unique(f[valid], return_inverse=True)
        return _Mesh(p[ids], inv.reshape(-1, 3), t[valid], h[ids], locked[ids])
    if name == "flipped":
        f = f.copy()
        for i, j, a, b in batch:
            f[i], f[j] = a, b
    else:
        p = p.copy()
        for i, target in batch:
            p[i] = target
    return _Mesh(p, f, t, h.copy(), locked)


def _shorten(mesh, batch, suspects, ref, cfg):
    """Try smaller projected moves on the same independent vertex stars."""
    p, f, _, h, _ = mesh
    order = np.array(sorted(suspects), dtype=int)
    ids = np.array([batch[k][0] for k in order])
    trial = np.array([batch[k][1] for k in order])
    moved = ref.query(0.5 * (p[ids] + trial))[2]
    key = np.full(len(p), -1)
    key[ids] = np.arange(len(ids))
    owner = key[f].max(axis=1)
    affected = owner >= 0
    cells = f[affected]
    parent = owner[affected]
    changed = p.copy()
    changed[ids] = moved
    old_n, old_q = _geom(p[cells])
    normal, q = _geom(changed[cells])
    ok = np.sum(old_n * normal, axis=1) >= np.cos(np.radians(cfg["max_normal_deg"]))
    a, b = cells, cells[:, [1, 2, 0]]
    lengths = np.linalg.norm(changed[a] - changed[b], axis=2)
    ok &= (lengths <= np.minimum(h[a], h[b]) * (1 + 1e-12)).all(axis=1)
    before = np.full(len(ids), np.inf)
    after = before.copy()
    np.minimum.at(before, parent, old_q)
    np.minimum.at(after, parent, np.where(ok, q, 0.0))
    better = (after > before + 1e-10) & np.any(moved != trial, axis=1)
    return {int(order[k]): (ids[k], moved[k]) for k in np.flatnonzero(better)}


def _suspects(mesh, name, batch, failure):
    """Identify proposals near failing probes. The entire next batch is rechecked."""
    p, f, t, _, _ = mesh
    live = np.ones(len(t), dtype=bool)
    if name == "flipped":
        action = np.full(len(t), -1)
        for k, (i, j, _, _) in enumerate(batch):
            action[i] = action[j] = k
    else:
        # The proposals in a batch have disjoint face stars.
        node = np.full(len(p), -1)
        node[[entry[0] for entry in batch]] = np.arange(len(batch))
        action = node[f].max(axis=1)
        if name == "collapsed":
            mapping = np.arange(len(p))
            for remove, keep in batch:
                mapping[remove] = keep
            new = mapping[f]
            live = ~np.any(new == new[:, [1, 2, 0]], axis=1)
    if failure.direction == "to_input":
        # In the trial surface removed collapsed faces no longer contribute.
        ids = action[live & (t == WALL)][failure.faces]
    else:
        # A reference point lost its target. Look for the closest changed
        # triangle on the pre-trial mesh, including any removed faces.
        changed = np.flatnonzero((t == WALL) & (action >= 0))
        if not len(changed):
            return set()
        _, i, _ = Reference(p, f[changed]).query(failure.points)
        ids = action[changed[i]]
    return set(ids[ids >= 0].tolist())


def _audit(mesh, ref, volume, cfg, limits, field):
    p, f, t, h, _ = mesh
    oriented = f.copy()
    if _orient(oriented, len(p)) or not np.array_equal(f, oriented):
        raise ValueError("inconsistent surface winding")
    error = abs(_volume(p, f) / volume - 1.0)
    if error > cfg["max_volume_change"] + 1.0e-12:
        raise ValueError("lumen volume drift")
    edges = _edges(f)
    a, b = edges.T
    length = np.linalg.norm(p[a] - p[b], axis=1)
    if field is not None:
        ids = np.unique(f[t == WALL])
        h[ids] = np.minimum(h[ids], field.sample(p[ids]))
        for (u, v), val in _wall_midpoints(p, f, t, field).items():
            if np.linalg.norm(p[u] - p[v]) > val * (1 + 1.0e-12):
                raise ValueError("centerline midpoint limit")
    if "proximity" in limits:
        _proximity(p, f, t, h, limits["proximity"], limits["min_size"])
    _grade(h, zip(a, b, length), limits.get("gradation", 0.5))
    if np.any(length > np.minimum(h[a], h[b]) * (1 + 1.0e-12)):
        raise ValueError("surface edge limit")
    other = Reference(p, f[t == WALL])
    report = {}
    for name, a, b in (("to_input", other, ref), ("from_input", ref, other)):
        try:
            report[name] = surface_distance.directed(
                a, b, cfg["max_deviation"], cfg["distance_bound"]
            )
        except surface_distance.Deviation as exc:
            exc.direction = name
            raise
    for measure in report.values():
        if measure["normal_angle_deg"] > cfg["max_normal_deg"] + 1.0e-8:
            raise ValueError("normal deviation")
    check_intersections(p, f, context="surface remeshing")
    return dict(**report, relative_volume_change=float(error))


def remesh(points, faces, tags, h, limits, source, field, report):
    cfg = settings(limits["remesh"])
    if len(faces) * cfg["passes"] > 3000000:
        raise ValueError("surface remeshing work budget exceeded")
    a, b, c = source
    ref = Reference(a, b[c == WALL])
    volume = _volume(a, b)
    if volume <= 0:
        raise ValueError("expected a closed outward surface")
    feature = classify(points, faces, tags, sharp_angle_deg=cfg["feature_angle_deg"])
    locked = np.zeros(len(points), dtype=bool)
    locked[feature["protected_nodes"]] = True
    locked[faces[tags != WALL]] = True
    for sphere in cfg["protect"]:
        selected = np.linalg.norm(points - sphere["center"], axis=1) <= sphere["radius"]
        if not selected.any():
            raise ValueError("surface protection region misses mesh")
        locked |= selected
    mesh = _Mesh(points, faces, tags, h.copy(), locked)
    totals = dict(collapsed=0, flipped=0, projected=0)
    dropped = {key: 0 for key in totals}
    shortened = 0
    skipped = {}
    result = None
    for _ in range(cfg["passes"]):
        prev = sum(totals.values())
        for name, fun in (("collapsed", _collapse), ("flipped", _flips), ("projected", _smooth)):
            if (
                (name == "collapsed" and not cfg["collapse_below"])
                or (name == "flipped" and not cfg["flip"])
                or (name == "projected" and not cfg["relaxation"])
            ):
                continue
            batch = list(fun(mesh, cfg, ref))
            # Bisect a rejected proposal. Invalid candidates cannot leak their
            # coordinates, size field or connectivity into the next round.
            retries = cfg["local_retries"]
            reductions = 0
            halvings = 0
            while halvings < 6:
                if not batch:
                    break
                candidate = _apply(mesh, name, batch)
                try:
                    result = _audit(candidate, ref, volume, cfg, limits, field)
                except ValueError as exc:
                    key = str(exc).split(":")[0]
                    skipped[key] = skipped.get(key, 0) + 1
                    if retries and isinstance(exc, surface_distance.Deviation):
                        remove = _suspects(mesh, name, batch, exc)
                        if remove:
                            retries -= 1
                            if name == "projected" and reductions < 3 and retries > 0:
                                revised = _shorten(mesh, batch, remove, ref, cfg)
                                for k, move in revised.items():
                                    batch[k] = move
                                shortened += len(revised)
                                reductions += 1
                                remove -= revised.keys()
                            dropped[name] += len(remove)
                            batch = [item for k, item in enumerate(batch) if k not in remove]
                            continue
                    batch = batch[: len(batch) // 2]
                    halvings += 1
                    continue
                mesh = candidate
                totals[name] += len(batch)
                break
        if sum(totals.values()) == prev:
            break
    if result is None:
        result = _audit(mesh, ref, volume, cfg, limits, field)
    if sum(totals.values()) < cfg["min_operations"]:
        raise ValueError("insufficient accepted surface operations")
    if report is not None:
        report["remesh"] = dict(
            **totals,
            protected_nodes=int(locked.sum()),
            before=_triangle_scores(points, faces[tags == WALL]),
            after=_triangle_scores(mesh.p, mesh.f[mesh.t == WALL]),
            rejected_batches=skipped,
            locally_removed_proposals=dropped,
            shortened_projection_trials=shortened,
            **result,
        )
    return mesh.p, mesh.f, mesh.t, mesh.h
