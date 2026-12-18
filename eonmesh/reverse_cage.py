"""Compute a coarse quad parameterisation and project it onto each STL wall."""

import subprocess
from dataclasses import dataclass

import igl
import meshio
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .reverse_wall import edges


@dataclass
class Reference:
    points: np.ndarray
    triangles: np.ndarray
    tree: igl.AABB
    rings: list


def reference(points, tri, ports, side):
    tree = igl.AABB()
    tree.init(points, tri)
    rings = []
    for port in ports:
        e = port.inner if side == 3 else port.outer
        c, v = port.center, port.normal
        a, b = points[e].transpose(1, 0, 2)
        a -= ((a - c) @ v)[:, None] * v
        b -= ((b - c) @ v)[:, None] * v
        rings.append((c, v, a, b - a))
    return Reference(points, tri, tree, rings)


def remesh(ref, folder, mmgs, size, balls):
    """Only the 2-D parameter mesh is simplified. Keep the original STL for projection."""
    ids, idx = np.unique(ref.triangles, return_inverse=True)
    v = ref.points[ids]
    f = idx.reshape(-1, 3).astype(np.int64)
    if len(f) > 13000:
        v, f, _, _ = igl.qslim(v, f.astype(np.int32), 13000, True)
    meshio.write_points_cells(folder / "wall.mesh", v, [("triangle", f)], file_format="medit")
    if balls:
        metric = np.full(len(v), 1.5 * size)
        for x, y, z, radius, h in balls:
            distance = np.maximum(0, norm(v - [x, y, z]) - radius)
            metric = np.minimum(metric, h + 0.4 * distance)
        with (folder / "wall.sol").open("w", encoding="ascii") as stream:
            stream.write(f"MeshVersionFormatted 2\nDimension 3\nSolAtVertices\n{len(v)}\n1 1\n")
            np.savetxt(stream, metric)
            stream.write("End\n")
    cmd = [
        mmgs,
        "-in",
        "wall.mesh",
        "-out",
        "patch.mesh",
        "-nr",
        "-hmin",
        str(min([size / 3, *[ball[-1] * 0.65 for ball in balls]])),
        "-hmax",
        str(size * 1.5),
        "-hausd",
        str(size * 0.2),
        "-hgrad",
        "1.4",
        "-v",
        "2",
    ]
    try:
        proc = subprocess.run(cmd, cwd=folder, capture_output=True, timeout=240)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("surface parameterisation timed out in MMGS") from exc
    if proc.returncode or not (folder / "patch.mesh").is_file():
        raise ValueError(
            "MMGS failed: " + (proc.stdout + proc.stderr)[-600:].decode(errors="replace")
        )
    m = meshio.read(folder / "patch.mesh")
    tri = m.cells_dict["triangle"].astype(np.int64)
    if len(igl.boundary_loop_all(tri)) != len(ref.rings):
        raise ValueError("MMGS changed the port count, reduce --patch-size")
    if len(tri) > 30000:
        raise ValueError("too many parametric faces, increase --patch-size")
    return m.points, tri


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1.0e-14)


def edgequality(p, t):
    q = p[t]
    u = np.roll(q, -1, 1) - q
    v = np.roll(q, 1, 1) - q
    j = np.cross(u, v)
    w = unit(j.mean(1))
    score = (j * w[:, None, :]).sum(2) / np.maximum(norm(u) * norm(v), 1.0e-16)
    return score


def match(p, t):
    # Split one boundary edge if necessary so that all triangles can be paired.
    if len(t) % 2:
        e, ids, c = edges(t)
        r = norm(p[e[:, 0]] - p[e[:, 1]])
        j = np.argmax(r * (c == 1))
        i, k = np.argwhere(ids == j)[0]
        a, b, d = np.roll(t[i], -k)
        t = t.copy()
        t[i] = [a, len(p), d]
        t = np.vstack((t, [len(p), b, d]))
        p = np.vstack((p, (p[a] + p[b]) / 2))
    e, ids, c = edges(t)
    if c.max() != 2:
        raise ValueError("non-manifold parameter mesh")
    order = np.argsort(ids.ravel())
    end = np.cumsum(c)
    a, b = order[end[c == 2] - 2], order[end[c == 2] - 1]
    x, y = a // 3, b // 3
    u, v = a % 3, b % 3
    quad = np.array([t[x, u], t[y, (v + 2) % 3], t[x, (u + 1) % 3], t[x, (u + 2) % 3]]).T
    score = edgequality(p, quad).min(1)
    # Cost favours convex, reasonably square unions.
    length = norm(p[quad] - p[np.roll(quad, 1, axis=1)])
    cost = (1 - score) ** 2 + 0.15 * (1 - length.min(1) / length.max(1)) + 0.06
    m = len(quad)
    n = len(t)
    E = np.vstack([x, y, quad[:, 0] + n, quad[:, 2] + n])
    A = coo_matrix(
        (np.ones(4 * m), (E.ravel(), np.tile(np.arange(m), 4))), shape=(n + len(p), m)
    ).tocsr()
    K = np.bincount(t.ravel())
    rim = np.unique(e[c == 1])
    hi = K - 3
    hi[rim] = K[rim] - 1
    lo = np.maximum(K - 6, 0)
    lo[rim] = np.maximum(K[rim] - 3, 0)
    # Fractional solutions are excluded. When minimising cost, avoid interior valence 2.
    sol = milp(
        cost,
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, np.r_[np.ones(n), lo], np.r_[np.ones(n), hi]),
        options={"time_limit": 240, "mip_rel_gap": 0.035},
    )
    if sol.x is None or not np.all(
        np.bincount(np.r_[x[sol.x > 0.5], y[sol.x > 0.5]], minlength=n) == 1
    ):
        raise ValueError("cannot pair triangles into patches, adjust --patch-size")
    q = quad[sol.x > 0.5]

    return p, q


def project(x, ref, rim):
    p, t, tree, rims = ref.points, ref.triangles, ref.tree, ref.rings
    out = tree.squared_distance(p, t, x)[2]
    near = np.argmin(norm(x[rim, None] - np.array([s[0] for s in rims])), axis=1)
    for k, (c, v, a, u) in enumerate(rims):
        m = rim[near == k]
        d = x[m, None] - a
        s = np.clip((d * u).sum(axis=2) / (u * u).sum(1), 0, 1)
        vec = d - s[:, :, None] * u
        out[m] = x[m] - vec[np.arange(len(m)), np.argmin((vec**2).sum(axis=2), axis=1)]
    return out


def relax(p, q, ref, iters=4, alpha=0.4):
    e, ids, c = edges(q)
    rim = np.unique(e[c == 1])
    i, j = e.T
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(p), len(p))).tocsr()
    A = A + A.T
    cnt = A @ np.ones((len(p), 1))

    p = project(p, ref, rim)
    for k in range(iters):
        z = A @ p / cnt
        z[rim] = p[rim]
        p = project(p * (1 - alpha) + z * alpha, ref, rim)
    return p


def as_tri(q):
    return q[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)


def ringband(p, q, ref):
    e, idx, c = edges(q)
    r = e[c == 1]
    rim = np.unique(r)
    old = np.arange(len(p))
    old[rim] = len(p) + np.arange(len(rim))
    d = np.stack([q, np.roll(q, -1, axis=1)], axis=-1)[c[idx] == 1]
    q = np.vstack((q, np.c_[d[:, 1], d[:, 0], old[d[:, 0]], old[d[:, 1]]]))
    t = as_tri(q)
    p = np.vstack((p, p[rim]))
    used = set()
    for loop in igl.boundary_loop_all(t):
        j = np.array(loop)
        a = np.array([s[0] for s in ref.rings])
        port = int(norm(a - p[j].mean(0)).argmin())
        if port in used or len(j) < 4:
            raise ValueError("ambiguous or collapsed port, reduce --patch-size")
        used.add(port)
        center, v, x, u = ref.rings[port]
        n = len(j)
        direction = p[j[0]] - center
        axis = unit(direction - v * float(direction @ v))
        v2 = np.cross(v, axis)
        if np.dot(v2, p[j[1]] - center) < 0:
            v2 = -v2
        ang = np.arange(n) * 2 * np.pi / n
        R = np.median(norm(x - center))
        p[j] = center + R * (np.cos(ang[:, None]) * axis + np.sin(ang[:, None]) * v2)
        pre = rim[j - len(old)]
        p[pre] = p[j] - v * min(0.65 * R, max(1.25, min(0.42 * R * 2 * np.pi / n, 3.2)))
    return p, q


def gridquads(g):
    return np.stack([g[:, :-1, :-1], g[:, 1:, :-1], g[:, 1:, 1:], g[:, :-1, 1:]], axis=-1)


def refine(p, g):
    grid = gridquads(g)
    q = grid.reshape(-1, 4)
    e, idx, c = edges(q)
    h = np.empty((len(g), 2 * g.shape[1] - 1, 2 * g.shape[2] - 1), dtype=np.int64)
    h[:, ::2, ::2] = g
    i = idx.reshape(grid.shape) + len(p)
    h[:, 1::2, :-1:2] = i[:, :, :, 0]
    h[:, 1::2, 2::2] = i[:, :, :, 2]
    h[:, 2::2, 1::2] = i[:, :, :, 1]
    h[:, :-1:2, 1::2] = i[:, :, :, 3]
    h[:, 1::2, 1::2] = (np.arange(len(q)) + len(p) + len(e)).reshape(grid.shape[:-1])
    a = np.vstack([p, p[e].mean(1), p[q].mean(1)])
    return a, h


def parameterize(ref, folder, mmgs, size, balls=()):
    p, t = remesh(ref, folder, mmgs, size, balls)
    p, q = match(p, t)
    p, q = ringband(p, q, ref)
    p = relax(p, q, ref, 4)
    g = q[:, [0, 3, 1, 2]].reshape(-1, 2, 2)
    for count in (4, 3, 2):
        p, g = refine(p, g)
        q = gridquads(g).reshape(-1, 4)
        p = relax(p, q, ref, count, 0.5)
    if not np.isfinite(p).all():
        raise ValueError("invalid projected surface")
    return p, g
