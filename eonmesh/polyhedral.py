"""Oriented planar-faced polyhedra with explicit owner/neighbor finite-volume data."""

from collections import defaultdict
from dataclasses import dataclass

import meshio
import numpy as np


def rotate(f):
    k = f.index(min(f))
    return f[k:] + f[:k]


def _closed(faces, context, *, sphere):
    """Every unoriented edge must occur twice, with opposite direction."""
    pending = set()
    seen = set()
    vertices = set()
    for face in faces:
        vertices.update(face)
        for a, b in zip(face, face[1:] + face[:1]):
            if (a, b) in seen:
                raise ValueError(f"{context} has a duplicate directed edge")
            seen.add((a, b))
            if (b, a) in pending:
                pending.remove((b, a))
            else:
                pending.add((a, b))
    if pending or not seen:
        raise ValueError(f"open {context}")
    if sphere and len(vertices) - len(seen) // 2 + len(faces) != 2:
        raise ValueError(f"{context} is not a topological ball")
    return np.asarray(sorted(vertices), dtype=np.int64)


def _geometry(p, faces):
    lengths = np.array([len(f) for f in faces])
    count = len(faces)
    normal = np.empty((count, 3))
    center = np.empty_like(normal)
    area = np.empty(count)
    for n in np.unique(lengths):
        idx = np.flatnonzero(lengths == n)
        for start in range(0, len(idx), 8192):
            ids = idx[start : start + 8192]
            f = np.array([faces[i] for i in ids])
            x = p[f]
            z = x - x[:, :1]
            cross = np.cross(z[:, 1:-1], z[:, 2:])
            raw = cross.sum(axis=1)
            size = np.linalg.norm(raw, axis=1)
            span = np.ptp(x, axis=1).max(axis=1)
            if (size <= 1e-13 * span**2).any() or not np.isfinite(size).all():
                raise ValueError("degenerate polyhedral face")
            unit = raw / size[:, None]
            if (np.abs(np.einsum("ijk,ik->ij", z, unit)).max(axis=1) > span * 1e-9).any():
                raise ValueError("nonplanar polyhedral face")
            delta = np.roll(z, -1, axis=1) - z
            turn = np.cross(np.roll(delta, 1, axis=1), delta)
            dot = np.einsum("ijk,ik->ij", turn, unit)
            weights = np.einsum("ijk,ik->ij", cross, unit)
            if (dot.min(axis=1) < -1e-12 * size).any() or (
                weights.min(axis=1) < -1e-12 * size
            ).any():
                raise ValueError("polyhedral faces must be convex with cyclic corners")
            center[ids] = x[:, 0] + np.einsum("ik,ikj->ij", weights, z[:, 1:-1] + z[:, 2:]) / (
                3 * size[:, None]
            )
            normal[ids] = unit
            area[ids] = size / 2
    return normal, center, area


def triangulate(x, face, center, normal, added):
    """Choose a high-quality fan. Collinear edge breaks may require a new face center."""
    if len(face) == 3:
        return [face]
    vertices = np.asarray(face, dtype=int)
    n = len(vertices)
    if n <= 24:
        seq = vertices[(np.arange(n)[:, None] + np.arange(n)) % n]
        trial = np.stack(
            (np.broadcast_to(seq[:, :1], (n, n - 2)), seq[:, 1:-1], seq[:, 2:]), axis=2
        )
        q = x[trial]
        a, b, c = q[:, :, 0], q[:, :, 1], q[:, :, 2]
        area = np.cross(b - a, c - a) @ normal
        scale = ((b - a) ** 2 + (c - a) ** 2 + (b - c) ** 2).sum(axis=2)
        quality = (area / scale).min(axis=1)
        if quality.max() > 1.0e-8:
            return [tuple(row) for row in trial[quality.argmax()].tolist()]
    k = len(x) + len(added)
    added.append(center)
    return [(face[j - 1], v, k) for j, v in enumerate(face)]


@dataclass
class Complex:
    points: np.ndarray
    cells: list
    faces: list
    vertices: list
    fields: dict

    def views(self, extra=None):
        a = self.fields
        grouping = defaultdict(list)
        for i, v in enumerate(self.vertices):
            grouping[len(v)].append(i)
        data = dict(
            PolyID=np.arange(len(self.cells)),
            RegionID=a["regions"],
            Volume_m3=a["volumes"],
            Convex=a["convex"].astype(np.int32),
            Centroid_m=a["centroids"],
        )
        if extra:
            data.update(extra)
        # VTU stores the full oriented polygon face stream of each polyhedron.
        groups = [(k, np.asarray(grouping[k])) for k in sorted(grouping)]
        blocks = [
            (
                "polyhedron" + str(k),
                [[np.array(f, dtype=np.int64) for f in self.cells[i]] for i in ids],
            )
            for k, ids in groups
        ]
        vol = meshio.Mesh(
            self.points,
            blocks,
            cell_data={key: [v[ids] for _, ids in groups] for key, v in data.items()},
        )
        # One triangulated visualization per exterior or material interface,
        # preserving the global polygon ID. The polygon stream is authoritative.
        tri = []
        face_id = []
        added = []
        for i in np.flatnonzero(a["tags"] > 0):
            pieces = triangulate(
                self.points, self.faces[i], a["face_centers"][i], a["normals"][i], added
            )
            tri.extend(pieces)
            face_id.extend([i] * len(pieces))
        ids = np.asarray(face_id, dtype=int)
        bnd = meshio.Mesh(
            np.vstack((self.points, added)) if added else self.points,
            [("triangle", np.asarray(tri))],
            cell_data={
                "FaceID": [ids],
                "BoundaryID": [a["tags"][ids]],
                "OwnerID": [a["owner"][ids]],
                "NeighborID": [a["neighbor"][ids]],
                "Normal": [a["normals"][ids]],
            },
        )
        return {"polyhedra.vtu": vol, "boundaries.vtu": bnd}

    def summary(self):
        a = self.fields
        shape = [len(row) for row in self.cells]
        regs = a["regions"]
        return dict(
            nodes=len(self.points),
            cells=len(self.cells),
            faces=len(self.faces),
            interior_faces=int(np.sum(a["neighbor"] >= 0)),
            boundary_faces=int(np.sum(a["neighbor"] < 0)),
            interface_faces=int(np.count_nonzero((a["tags"] > 0) & (a["neighbor"] >= 0))),
            min_faces=min(shape),
            max_faces=max(shape),
            nonconvex=int((~a["convex"]).sum()),
            min_volume_m3=float(a["volumes"].min()),
            volume_m3=float(a["volumes"].sum()),
            region_volumes_m3={
                str(int(k)): float(a["volumes"][regs == k].sum()) for k in np.unique(regs)
            },
        )


def audit(points, cells, regions, labels, *, connected=True):
    """Validate incidence, balance and signed moments. Each cell has outward face cycles."""
    p, r = np.asarray(points), np.asarray(regions)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or p.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or not cells
        or r.shape != (len(cells),)
        or r.dtype.kind not in "iu"
        or r.min() < 1
    ):
        raise ValueError("invalid polyhedral geometry or regions")
    p = p.astype(float)
    if len(np.unique(p, axis=0)) != len(p):
        raise ValueError("duplicate polyhedral points")
    uses = {}
    vertices = []
    actual = []
    for i, faces in enumerate(cells):
        if len(faces) < 4:
            raise ValueError("too few polyhedron faces")
        normalized = []
        for raw in faces:
            f = tuple(raw)
            if (
                len(f) < 3
                or len(f) != len(set(f))
                or min(f) < 0
                or max(f) >= len(p)
                or any(not isinstance(k, (int, np.integer)) or isinstance(k, bool) for k in f)
            ):
                raise ValueError("invalid polyhedral face connectivity")
            f = tuple(map(int, f))
            normalized.append(f)
            key = tuple(sorted(f))
            if key not in uses:
                uses[key] = (f, i, -1)
            else:
                old, owner, other = uses[key]
                if other >= 0 or owner == i or rotate(old) != rotate(f[::-1]):
                    raise ValueError("inconsistent polyhedral face orientation or incidence")
                if r[i] < r[owner]:
                    uses[key] = (f, i, owner)
                else:
                    uses[key] = (old, owner, i)
        vertices.append(_closed(normalized, "polyhedral cell", sphere=True))
        actual.append(normalized)
    if len(np.unique(np.concatenate(vertices))) != len(p):
        raise ValueError("unused polyhedral points")
    marks = dict(labels)
    faces = []
    owners = []
    neighbors = []
    tags = []
    adjacent = [[] for _ in cells]
    outside = []
    for key, (f, i, j) in uses.items():
        tag = 0
        if j < 0 or r[i] != r[j]:
            tag = marks.pop(key, None)
            if not isinstance(tag, (int, np.integer)) or tag <= 0:
                raise ValueError("unmarked polyhedral exterior or material interface")
        if j < 0:
            outside.append(f)
        else:
            adjacent[i].append(j)
            adjacent[j].append(i)
        faces.append(f)
        owners.append(i)
        neighbors.append(j)
        tags.append(int(tag))
    if marks:
        raise ValueError("orphaned polyhedral face labels")
    _closed(outside, "polyhedral exterior", sphere=False)
    if connected:
        stack = [0]
        seen = {0}
        while stack:
            for j in adjacent[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        if len(seen) != len(cells):
            raise ValueError("polyhedral volume is not face connected")
    normal, center, area = _geometry(p, faces)
    owner, neighbor = np.asarray(owners), np.asarray(neighbors)
    inside = np.flatnonzero(neighbor >= 0)
    sides = np.r_[np.arange(len(faces)), inside]
    ids = np.r_[owner, neighbor[inside]]
    columns = np.r_[np.ones(len(faces)), -np.ones(len(inside))][:, None] * normal[sides]
    outward = area[sides, None] * columns
    residue = np.zeros((len(cells), 3))
    np.add.at(residue, ids, outward)
    weights = np.bincount(ids, weights=area[sides])
    if (np.linalg.norm(residue, axis=1) > 1.0e-10 * weights).any():
        raise ValueError("polyhedron area vectors fail closure")
    origins = np.asarray([p[v].mean(axis=0) for v in vertices])
    x = center[sides] - origins[ids]
    d = np.einsum("ij,ij->i", x, outward) / 3
    volumes = np.bincount(ids, weights=d)
    if not np.isfinite(volumes).all() or (volumes <= 1.0e-14 * weights**1.5).any():
        raise ValueError("nonpositive or unresolved polyhedron volume")
    moments = np.zeros_like(origins)
    np.add.at(moments, ids, 0.75 * d[:, None] * x)
    centroids = origins + moments / volumes[:, None]
    convex = np.ones(len(cells), dtype=bool)
    order = np.argsort(ids, kind="stable")
    offsets = np.r_[0, np.cumsum([len(f) for f in actual])]
    for i, v in enumerate(vertices):
        k = order[offsets[i] : offsets[i + 1]]
        signed = (p[v] - origins[i]) @ columns[k].T - np.einsum("ij,ij->i", x[k], columns[k])
        convex[i] = signed.max() <= 1.0e-10 * np.sqrt(weights[i])
    arrays = dict(
        points=p,
        regions=r,
        owner=owner,
        neighbor=neighbor,
        tags=np.asarray(tags),
        face_offsets=np.r_[0, np.cumsum([len(f) for f in faces])],
        face_nodes=np.fromiter((k for f in faces for k in f), dtype=np.int64),
        normals=normal,
        face_centers=center,
        areas=area,
        volumes=volumes,
        centroids=centroids,
        convex=convex,
    )
    return Complex(p, actual, faces, vertices, arrays)


def match_tet_domain(obj, p, t, r, a, tags):
    """Recheck trace areas, orientation, first moments and separate material measures."""
    q = obj.fields
    origin = p.mean(axis=0)
    length = float(np.ptp(p, axis=0).max())
    A, B, C = p[a.faces.T]
    vector = np.cross(B - A, C - A) / 2
    area = np.linalg.norm(vector, axis=1)
    if set(tags.tolist()) != set(q["tags"][q["tags"] != 0].tolist()):
        raise ValueError("lost polyhedral boundary or material tags")
    for tag in np.unique(tags):
        m = tags == tag
        n = q["tags"] == tag
        target = q["areas"][n]
        before = area[m].sum()
        center = (A[m] + B[m] + C[m]) / 3 - origin
        if (
            not np.isclose(before, target.sum(), rtol=1e-9, atol=0)
            or np.linalg.norm(vector[m].sum(axis=0) - target @ q["normals"][n]) > before * 1e-9
            or np.linalg.norm(area[m] @ center - target @ (q["face_centers"][n] - origin))
            > 1e-9 * before * length
        ):
            raise ValueError(f"polyhedral trace {tag} differs from tetrahedral source")
    for code in np.unique(r):
        i, j = r == code, q["regions"] == code
        source = a.volumes[i]
        target = q["volumes"][j]
        delta = source @ (p[t[i]].mean(axis=1) - origin) - target @ (q["centroids"][j] - origin)
        if (
            not np.isclose(source.sum(), target.sum(), rtol=1e-9, atol=0)
            or np.linalg.norm(delta) > source.sum() * length * 1e-9
        ):
            raise ValueError("polyhedral material volume or first moment differs")


def kernel_point(a, i, ids):
    """A positive cone point for a planar-faced star-shaped cell."""
    origin = a["centroids"][i]
    normal = a["normals"][ids] * np.where(a["owner"][ids] == i, 1.0, -1.0)[:, None]
    unit = a["volumes"][i] ** (1 / 3)
    b = np.einsum("ij,ij->i", a["face_centers"][ids] - origin, normal) / unit
    if b.min() > 1.0e-6:
        return origin
    from scipy.optimize import linprog

    lp = linprog(
        [0.0, 0.0, 0.0, -1.0],
        A_ub=np.column_stack((normal, np.ones(len(b)))),
        b_ub=b,
        bounds=(None, None),
        method="highs",
    )
    if not lp.success or lp.x[3] < 1.0e-9 or np.min(b - normal @ lp.x[:3]) < 1.0e-10:
        raise ValueError(
            f"cut cell {i} is not star-shaped, use a finer grid or split the fragments"
        )
    return origin + lp.x[:3] * unit
