"""Conservative vertex relaxation and short-edge contraction on a material dual.

Only nonphysical vertices are moved. A fixed kernel point cones each cell's
oriented surface triangles into a positive simplicial complex. Local edits use
its link and signed-volume tests, without changing any physical polygon.
"""

from itertools import combinations

import numpy as np

from .polyhedral import audit, kernel_point, triangulate
from .quality import analyze
from .schema import keys, number


def settings(raw):
    cfg = dict(
        passes=2,
        collapse_below=0.4,
        smoothing=0.55,
        max_collapses=80,
        max_moves=200,
        search=400,
        max_outflow=0.35,
        min_volume_fraction=0.6,
        min_triangle_quality=0.12,
        min_fan_quality=0.04,
        preserve_convex=True,
        cosine_target=0.1,
        required_min_cosine=None,
        orthogonal_passes=2,
    )
    keys(raw, (), cfg)
    cfg.update(raw)
    if (
        type(cfg["passes"]) is not int
        or not 1 <= cfg["passes"] <= 12
        or any(
            type(cfg[k]) is not int or not 0 <= cfg[k] <= 10000
            for k in ("max_collapses", "max_moves", "search")
        )
        or not cfg["search"]
        or type(cfg["orthogonal_passes"]) is not int
        or not 0 <= cfg["orthogonal_passes"] <= 10
        or (
            cfg["required_min_cosine"] is not None
            and not -1
            <= number(cfg["required_min_cosine"], "required_min_cosine", positive=False)
            <= 1
        )
        or type(cfg["preserve_convex"]) is not bool
        or any(
            not 0 <= number(cfg[k], k, positive=False) <= 1
            for k in (
                "smoothing",
                "cosine_target",
                "collapse_below",
                "max_outflow",
                "min_volume_fraction",
                "min_triangle_quality",
                "min_fan_quality",
            )
        )
        or not 0 < cfg["max_outflow"] < 1
        or not cfg["min_volume_fraction"]
    ):
        raise ValueError("invalid dual mesh relaxation limits")
    return cfg


def _tri_quality(p):
    a, b, c = p.transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    norm = ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2).sum(axis=1)
    return 2 * np.sqrt(3.0) * np.linalg.norm(area, axis=1) / norm


def _chain(link, row):
    for n in range(1, len(row) + 1):
        link.update(combinations(row, n))


def _summary(q):
    return dict(min=float(q.min()), p05=float(np.percentile(q, 5)), mean=float(q.mean()))


def _orthogonality(obj):
    a = obj.fields
    where = a["neighbor"] >= 0
    delta = a["centroids"][a["neighbor"][where]] - a["centroids"][a["owner"][where]]
    cosine = np.einsum("ij,ij->i", delta, a["normals"][where]) / np.linalg.norm(delta, axis=1)
    if not np.isfinite(cosine).all():
        raise ValueError("coincident dual centroids prevent orthogonality measurement")
    return dict(
        **_summary(cosine),
        nonpositive=int(np.sum(cosine <= 0)),
        area_weighted_mean=float(np.average(cosine, weights=a["areas"][where])),
    )


class Network:
    def __init__(self, obj, cfg):
        self.cfg = cfg
        self.obj = obj
        self.p = obj.points.copy()
        self.v0 = obj.fields["volumes"]
        self.volume = self.v0.copy()
        self.centroid = obj.fields["centroids"].copy()
        self.corrected = 0
        self.fixed = np.zeros(len(self.p), bool)
        self.touched = np.zeros(len(obj.faces), bool)
        a = obj.fields
        tri, face, extras = [], [], []
        adjacent = [[] for _ in obj.cells]
        for i, polygon in enumerate(obj.faces):
            parts = triangulate(self.p, polygon, a["face_centers"][i], a["normals"][i], extras)
            tri.extend(parts)
            face.extend([i] * len(parts))
            if a["tags"][i]:
                self.fixed[list(polygon)] = True
            adjacent[a["owner"][i]].append(i)
            if a["neighbor"][i] >= 0:
                adjacent[a["neighbor"][i]].append(i)
        if extras:
            raise ValueError("dual face requires an additional vertex")
        self.tri = np.asarray(tri, dtype=np.int64)
        self.face = np.asarray(face)
        self.live = np.ones(len(tri), bool)
        self.owner = a["owner"][self.face]
        self.other = a["neighbor"][self.face]
        self.center = np.array(
            [kernel_point(a, i, np.asarray(ids)) for i, ids in enumerate(adjacent)]
        )
        self.touch = [set() for _ in self.p]
        self.around = [set() for _ in self.center]
        for i, (row, k, j) in enumerate(
            zip(self.tri.tolist(), self.owner, self.other, strict=True)
        ):
            for v in row:
                self.touch[v].add(i)
            self.around[k].add(i)
            if j >= 0:
                self.around[j].add(i)
        self.collapses = []
        self.moves = []
        self.offset = [0]
        self.donors, self.receivers, self.flux = [], [], []
        self.swept_centers = []
        self.initial = self.verify()

    def _cones(self, idx, faces):
        interior = self.other[idx] >= 0
        row = np.vstack((faces, faces[interior, ::-1]))
        cell = np.r_[self.owner[idx], self.other[idx][interior]]
        return np.column_stack((cell + len(self.p), row)), cell

    def verify(self):
        ids = np.flatnonzero(self.live)
        t, cell = self._cones(ids, self.tri[ids])
        vertices, loc = np.unique(t, return_inverse=True)
        p = np.vstack((self.p, self.center))[vertices]
        test = analyze(p, loc.reshape(-1, 4), self.obj.fields["regions"][cell])
        if not np.allclose(np.bincount(cell, weights=test.volumes), self.volume, rtol=1e-9, atol=0):
            raise ValueError("dual fan volume and swept face volumes differ")
        return dict(
            fan_quality=_summary(test.mean_ratio),
            triangle_quality=_summary(_tri_quality(self.p[self.tri[ids]])),
        )

    def _link(self, v, second=None):
        ids = np.asarray(sorted(self.touch[v]))
        t, _ = self._cones(ids, self.tri[ids])
        result = set()
        for row in t.tolist():
            if second is None or second in row:
                _chain(result, sorted(k for k in row if k != v and k != second))
        return result

    def _supports(self, u, target, destination, cells):
        # Preserve requested convex cells by testing every updated supporting plane.
        for k in cells:
            if not self.obj.fields["convex"][k]:
                continue
            ids = np.asarray(sorted(self.around[k]))
            f = self.tri[ids].copy()
            if target is not None:
                keep = ~((f == u).any(axis=1) & (f == target).any(axis=1))
                f, ids = f[keep], ids[keep]
            x = self.p[f]
            x[f == u] = destination
            a, b, c = x.transpose(1, 0, 2)
            n = np.cross(b - a, c - a) * np.where(self.owner[ids] == k, 1, -1)[:, None]
            span = self.v0[k] ** (1 / 3)
            if (
                np.einsum("ijk,jk->ij", x.reshape(-1, 3)[:, None] - a, n)
                > 1e-11 * span * np.linalg.norm(n, axis=1)
            ).any():
                return False
        return True

    def _quality(self, ids, xyz):
        a, b, c = xyz.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        area2 = np.linalg.norm(normal, axis=1)
        left, right = self.center[self.owner[ids]], self.center[self.other[ids]]
        heights = np.stack(
            (np.einsum("ij,ij->i", a - left, normal), np.einsum("ij,ij->i", right - a, normal)),
            axis=1,
        )
        if np.any(heights <= 0) or np.any(area2 == 0):
            return None
        edge = ((a - b) ** 2 + (a - c) ** 2 + (b - c) ** 2).sum(axis=1)
        d = np.stack([((xyz - v[:, None]) ** 2).sum(axis=(1, 2)) for v in (left, right)], axis=1)
        fans = 12 * np.cbrt(heights * 0.5) ** 2 / (d + edge[:, None])
        return fans.ravel(), 2 * np.sqrt(3.0) * area2 / edge

    def _cosine(self, ids):
        a, b, c = self.p[self.tri[ids]].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        d = self.centroid[self.other[ids]] - self.centroid[self.owner[ids]]
        return np.einsum("ij,ij->i", n, d) / (np.linalg.norm(n, axis=1) * np.linalg.norm(d, axis=1))

    def _angles(self, u, destination, cells, centers, lost, correct):
        # A move changes the centroids even for faces not incident to the vertex.
        idx = np.asarray(sorted(set.union(*(self.around[k] for k in cells))))
        idx = idx[self.other[idx] >= 0]
        before = self._cosine(idx)
        if len(lost):
            idx = idx[~np.isin(idx, lost)]
        original = self.p[u].copy()
        old = self.centroid[cells]
        try:
            self.p[u] = destination
            self.centroid[cells] = centers
            after = self._cosine(idx)
        finally:
            self.p[u] = original
            self.centroid[cells] = old
        if not len(after) or not np.isfinite(after).all():
            return False
        target = self.cfg["cosine_target"]
        if (
            after.min() < min(before.min(), target) - 1e-11
            or (after <= 0).sum() > (before <= 0).sum()
        ):
            return False

        def loss(v):
            return (np.maximum(target - v, 0.0) ** 2).sum()

        return loss(after) <= loss(before) + (-1e-11 if correct else 1e-11)

    def attempt(self, u, destination, target=None, *, correct=False):
        ids = np.asarray(sorted(self.touch[u]))
        if not len(ids) or self.fixed[u] or self.other[ids].min() < 0:
            return False
        f = self.tri[ids]
        old = self.p[f]
        q0 = self._quality(ids, old)
        if q0 is None:
            raise ValueError("nonpositive dual fan before adjustment")
        keep = np.ones(len(ids), bool) if target is None else ~(f == target).any(axis=1)
        if not keep.any():
            return False
        displaced = old.copy()
        displaced[f == u] = destination
        q = self._quality(ids[keep], displaced[keep])
        if q is None:
            return False
        for x, y, key in zip(q0, q, ("min_fan_quality", "min_triangle_quality"), strict=True):
            lower = max(self.initial[key[4:]]["min"], self.cfg[key])
            if y.min() < min(x.min(), lower) - 1e-12:
                return False
            if (
                target is None
                and not correct
                and (y.min() < x.min() - 1e-12 or y.mean() < x.mean() - 1e-12)
            ):
                return False
        if target is None and not correct and q[0].mean() < q0[0].mean() + 1e-10:
            return False
        # For one moving corner the oriented swept tetrahedron volume is exact.
        a, b, c = old.transpose(1, 0, 2)
        signed = np.cross(b - a, c - a) @ (destination - self.p[u]) / 6
        signed[~keep] = 0.0
        src = np.where(signed > 0, self.other[ids], self.owner[ids])
        dst = np.where(signed > 0, self.owner[ids], self.other[ids])
        amount = abs(signed)
        cells, ij = np.unique(np.r_[src, dst], return_inverse=True)
        i, j = ij.ravel().reshape(2, -1)
        loss = np.bincount(i, weights=amount, minlength=len(cells))
        gain = np.bincount(j, weights=amount, minlength=len(cells))
        newvol = self.volume[cells] + gain - loss
        if (
            (loss > self.cfg["max_outflow"] * self.volume[cells]).any()
            or (newvol < self.cfg["min_volume_fraction"] * self.v0[cells]).any()
            or (newvol * self.cfg["min_volume_fraction"] > self.v0[cells]).any()
        ):
            return False
        if target is not None:
            if self._link(u) & self._link(target) != self._link(u, target):
                return False
        if self.cfg["preserve_convex"] and not self._supports(u, target, destination, cells):
            return False
        middle = (a + b + c + destination) / 4
        moment = np.zeros((len(cells), 3))
        np.add.at(moment, i, -amount[:, None] * (middle - self.centroid[src]))
        np.add.at(moment, j, amount[:, None] * (middle - self.centroid[dst]))
        centroid = self.centroid[cells] + moment / newvol[:, None]
        if not self._angles(u, destination, cells, centroid, ids[~keep], correct):
            return False
        self.centroid[cells] = centroid
        self.volume[cells] = newvol
        self.corrected += int(correct)
        nonzero = amount > 0
        self.donors.extend(src[nonzero])
        self.receivers.extend(dst[nonzero])
        self.flux.extend(amount[nonzero])
        self.swept_centers.extend(middle[nonzero])
        self.offset.append(len(self.flux))
        self.touched[self.face[ids]] = True
        if target is None:
            self.moves.append(u)
            self.p[u] = destination
        else:
            self.collapses.append((u, target))
            for k in ids[~keep]:
                for v in self.tri[k]:
                    self.touch[v].remove(k)
                self.live[k] = False
                self.around[self.owner[k]].remove(k)
                self.around[self.other[k]].remove(k)
            self.touch[target].update(self.touch[u])
            self.touch[u].clear()
            self.tri[ids[keep]] = np.where(f[keep] == u, target, f[keep])
        return True

    def orthogonalize(self):
        target = self.cfg["cosine_target"]
        if not self.cfg["smoothing"]:
            return
        for _ in range(self.cfg["orthogonal_passes"]):
            start = self.corrected
            ids = np.flatnonzero(self.live & (self.other >= 0))
            score = self._cosine(ids)
            worst = np.full(len(self.p), np.inf)
            np.minimum.at(worst, self.tri[ids].ravel(), np.repeat(score, 3))
            nodes = np.flatnonzero(~self.fixed & (worst < target))
            for u in nodes[np.argsort(worst[nodes], kind="stable")[: self.cfg["search"]]]:
                if len(self.moves) >= self.cfg["max_moves"]:
                    return
                idx = np.asarray(sorted(self.touch[u]))
                row = self.tri[idx]
                at = np.argmax(row == u, axis=1)
                f = np.take_along_axis(row, (at[:, None] + np.arange(3)) % 3, axis=1)
                a, b, c = self.p[f].transpose(1, 0, 2)
                raw = np.cross(b - a, c - a)
                size = np.linalg.norm(raw, axis=1)
                n = raw / size[:, None]
                d = self.centroid[self.other[idx]] - self.centroid[self.owner[idx]]
                d /= np.linalg.norm(d, axis=1)[:, None]
                cosine = np.einsum("ij,ij->i", d, n)
                g = (d - cosine[:, None] * n) / size[:, None]
                gradient = np.maximum(target - cosine, 0) @ np.cross(b - c, g)
                length = np.linalg.norm(gradient)
                if length == 0:
                    continue
                step = self.cfg["smoothing"] * np.linalg.norm(b - a, axis=1).min() * 0.45
                for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    if self.attempt(
                        u, self.p[u] + scale * step * (gradient / length), correct=True
                    ):
                        break
            if self.corrected == start:
                break

    def contract(self):
        if len(self.collapses) >= self.cfg["max_collapses"] or not self.cfg["collapse_below"]:
            return
        # Only actual polygon sides may be removed, never an artificial fan diagonal.
        edges = set()
        for i, face in enumerate(self.obj.faces):
            if not self.touched[i]:
                edges.update(tuple(sorted(pair)) for pair in zip(face, face[1:] + face[:1]))
        if not edges:
            return
        e = np.asarray(sorted(edges))
        lengths = np.linalg.norm(self.p[e[:, 0]] - self.p[e[:, 1]], axis=1)
        size = np.bincount(e.ravel(), weights=np.repeat(lengths, 2), minlength=len(self.p))
        degree = np.bincount(e.ravel(), minlength=len(self.p))
        scale = size / np.maximum(degree, 1)
        score = lengths / np.maximum(*scale[e].T)
        order = np.argsort(score, kind="stable")
        tried = 0
        for k in order:
            u, v = e[k]
            if (
                score[k] >= self.cfg["collapse_below"]
                or tried >= self.cfg["search"]
                or len(self.collapses) >= self.cfg["max_collapses"]
            ):
                break
            if not self.touch[u] or not self.touch[v] or not self.touch[u] & self.touch[v]:
                continue
            if self.fixed[u] and self.fixed[v]:
                continue
            tried += 1
            for a, b in ((u, v), (v, u)):
                if not self.fixed[a] and self.attempt(a, self.p[b], b):
                    break

    def relax(self):
        if len(self.moves) >= self.cfg["max_moves"] or not self.cfg["smoothing"]:
            return
        ids = np.flatnonzero(self.live)
        worst = np.full(len(self.p), np.inf)
        np.minimum.at(
            worst, self.tri[ids].ravel(), np.repeat(_tri_quality(self.p[self.tri[ids]]), 3)
        )
        candidates = np.flatnonzero(np.isfinite(worst) & ~self.fixed)
        for v in candidates[np.argsort(worst[candidates], kind="stable")[: self.cfg["search"]]]:
            if len(self.moves) >= self.cfg["max_moves"]:
                break
            face = self.tri[sorted(self.touch[v])]
            nodes = np.unique(face)
            delta = self.p[nodes[nodes != v]].mean(axis=0) - self.p[v]
            for step in (1.0, 0.5, 0.25, 0.125):
                if self.attempt(v, self.p[v] + step * self.cfg["smoothing"] * delta):
                    break

    def result(self):
        # Untouched polygons keep their original polygonal representation.
        rows = [[] for _ in self.obj.cells]
        labels = {}
        retained = np.flatnonzero([bool(ids) for ids in self.touch])
        old = np.full(len(self.p), -1, dtype=np.int64)
        old[retained] = np.arange(len(retained))

        def add(face, i, j, code):
            f = tuple(int(old[v]) for v in face)
            rows[i].append(f)
            if j >= 0:
                rows[j].append(f[::-1])
            if code:
                labels[tuple(sorted(f))] = int(code)

        a = self.obj.fields
        for k in np.flatnonzero(~self.touched):
            add(self.obj.faces[k], a["owner"][k], a["neighbor"][k], a["tags"][k])
        for k in np.flatnonzero(self.live & self.touched[self.face]):
            add(self.tri[k], self.owner[k], self.other[k], 0)
        obj = audit(self.p[retained], rows, a["regions"], labels)
        b = obj.fields
        if (
            np.linalg.norm(b["centroids"] - self.centroid, axis=1) > self.v0 ** (1 / 3) * 1e-9
        ).any():
            raise ValueError("swept polyhedral first moments differ after assembly")
        if not np.allclose(b["volumes"], self.volume, atol=0, rtol=1e-9):
            raise ValueError("swept polyhedral volumes differ after assembly")
        if self.cfg["preserve_convex"] and np.any(a["convex"] & ~b["convex"]):
            raise ValueError("lost a convex material dual")
        if (
            not np.array_equal(self.p[self.fixed], self.obj.points[self.fixed])
            or (old[self.fixed] < 0).any()
        ):
            raise ValueError("dual adjustment modified a protected surface")
        mapping = dict(
            vertex_source=retained,
            collapsed_edges=np.asarray(self.collapses, dtype=np.int64).reshape(-1, 2),
            smoothed_nodes=np.asarray(self.moves, dtype=np.int64),
            flux_offset=np.asarray(self.offset, dtype=np.int64),
            source_cell=np.asarray(self.donors, dtype=np.int64),
            target_cell=np.asarray(self.receivers, dtype=np.int64),
            swept_volume_m3=np.asarray(self.flux, dtype=float),
            kernel_points_m=self.center,
            original_volume_m3=self.v0,
            original_centroid_m=self.obj.fields["centroids"],
            swept_centroid_m=np.asarray(self.swept_centers, dtype=float).reshape(-1, 3),
        )
        return obj, mapping


def remap(mapping, values, regions, target, *, linear=None):
    """Upwind remap with an optional bounded, conservative linear reconstruction.

    The limiter scales the correction with a common coefficient per event and
    field. Every face of an event sees the same initial cell means and gradients.
    """
    source = mapping["source_cell"]
    dest = mapping["target_cell"]
    flux = mapping["swept_volume_m3"]
    offset = mapping["flux_offset"]
    if not np.array_equal(regions[source], regions[dest]):
        raise ValueError("dual sweep crossed a material boundary")
    volume = mapping["original_volume_m3"].copy()
    v = np.asarray(values).reshape(len(volume), -1)
    original = v * volume[:, None]
    mass = original.copy()
    if linear is not None:
        gradient, lower, upper = linear
        gradient_mass = volume[:, None, None] * gradient
        origin = mapping["original_centroid_m"][0]
        moment = (mapping["original_centroid_m"] - origin) * volume[:, None]
    for lo, hi in zip(offset[:-1], offset[1:], strict=True):
        i, j, f = source[lo:hi], dest[lo:hi], flux[lo:hi]
        if not len(i):
            continue
        amount = mass[i] * (f / volume[i])[:, None]
        if linear is not None:
            ids, ij = np.unique(np.r_[i, j], return_inverse=True)
            a, b = ij.ravel().reshape(2, -1)
            x = mapping["swept_centroid_m"][lo:hi] - origin
            delta = x - moment[i] / volume[i, None]
            carried = gradient_mass[i] * (f / volume[i])[:, None, None]
            linear_flux = np.einsum("nij,ni->nj", carried, delta)
            correction = np.zeros((len(ids), v.shape[1]))
            np.add.at(correction, a, -linear_flux)
            np.add.at(correction, b, linear_flux)
            np.add.at(gradient_mass, i, -carried)
            np.add.at(gradient_mass, j, carried)
            np.add.at(moment, i, -f[:, None] * x)
            np.add.at(moment, j, f[:, None] * x)
        np.add.at(volume, i, -f)
        np.add.at(volume, j, f)
        np.add.at(mass, i, -amount)
        np.add.at(mass, j, amount)
        if linear is not None:
            bound = np.where(correction > 0, upper[ids], lower[ids])
            room = bound * volume[ids, None] - mass[ids]
            factor = np.ones_like(correction)
            np.divide(room, correction, out=factor, where=correction != 0)
            alpha = np.clip(factor.min(axis=0), 0.0, 1.0)
            mass[ids] += correction * alpha
    if not np.allclose(volume, target, rtol=1e-9, atol=0) or not np.isfinite(mass).all():
        raise ValueError("dual transfer volume or mass discrepancy")
    result = mass / target[:, None]
    errors = {}
    for k in np.unique(regions):
        ids = regions == k
        scale = np.maximum(np.abs(original[ids]).sum(axis=0), 1e-300)
        residual = np.abs(target[ids] @ result[ids] - original[ids].sum(axis=0)) / scale
        if residual.max() > 1e-10:
            raise ValueError("dual transfer material integral discrepancy")
        if linear is not None:
            low, high = lower[ids], upper[ids]
        else:
            low, high = v[ids].min(axis=0), v[ids].max(axis=0)
        slack = np.maximum(abs(low), abs(high)) * 2e-9
        if (result[ids] < low - slack).any() or (result[ids] > high + slack).any():
            raise ValueError("dual transfer created a new extremum")
        errors[str(int(k))] = float(residual.max())
    return result.reshape(values.shape), errors


def improve(obj, options, fields, *, convex=False, linear=None):
    cfg = settings(options)
    if convex:
        cfg["preserve_convex"] = True
    if len(obj.faces) > 200000:
        raise ValueError("dual geometry adjustment supports up to 200000 polygons")
    net = Network(obj, cfg)
    before = net.initial
    before["orthogonality_cosine"] = _orthogonality(obj)
    for _ in range(cfg["passes"]):
        n = len(net.offset)
        net.contract()
        net.orthogonalize()
        net.relax()
        if len(net.offset) == n:
            break
    after = net.verify()
    new, mapping = net.result()
    after["orthogonality_cosine"] = _orthogonality(new)
    if (
        cfg["required_min_cosine"] is not None
        and after["orthogonality_cosine"]["min"] < cfg["required_min_cosine"]
    ):
        raise ValueError("dual mesh did not reach the required minimum orthogonality cosine")
    out = {}
    errors = {}
    r, volume = new.fields["regions"], new.fields["volumes"]
    constant, _ = remap(mapping, np.ones(len(r)), r, volume)
    # A linear field evaluated at each final centroid must be reproduced.
    x = obj.fields["centroids"] - obj.points[0]
    expected = new.fields["centroids"] - obj.points[0]
    affine = (
        np.broadcast_to(np.eye(3), (len(r), 3, 3)),
        np.broadcast_to((obj.points - obj.points[0]).min(axis=0), x.shape),
        np.broadcast_to((obj.points - obj.points[0]).max(axis=0), x.shape),
    )
    probe, _ = remap(mapping, x, r, volume, linear=affine)
    affine_error = float(
        np.max(np.linalg.norm(probe - expected, axis=1)) / np.ptp(obj.points, axis=0).max()
    )
    if affine_error > 1e-9:
        raise ValueError("dual affine transfer check failed")
    for name, values in fields.items():
        reconstruction = linear if name == "MaterialP1" else None
        out[name], errors[name] = remap(mapping, values, r, volume, linear=reconstruction)
        if reconstruction is not None:
            mapping.update(
                initial_gradient=linear[0], material_minimum=linear[1], material_maximum=linear[2]
            )
    info = dict(
        settings=cfg,
        before=before,
        after=after,
        collapsed_edges=len(net.collapses),
        smooth_moves=len(net.moves),
        orthogonal_moves=net.corrected,
        protected_nodes=int(net.fixed.sum()),
        transfers=len(net.flux),
        max_constant_error=float(np.abs(constant - 1).max()),
        relative_affine_error=affine_error,
        max_cell_volume_change=float(np.abs(volume / net.v0 - 1).max()),
        regional_integral_error=errors,
    )
    return new, mapping, out, info
