"""Tensor-product spline fitting, bidirectional projection and seam fairing."""

import igl
import numpy as np
from igl.copyleft import cgal
from scipy.interpolate import BSpline
from scipy.sparse import coo_matrix, diags

from .reverse_cage import as_tri, gridquads, norm, refine, unit
from .reverse_wall import edges


def basis(k):
    T = np.r_[np.zeros(3), np.linspace(0, 1, k - 2), np.ones(3)]
    return BSpline(T, np.eye(k), 3)


def matrix(m, k, damp):
    b = basis(k)
    B = b(np.linspace(0, 1, m))

    # Tikhonov regularisation of curvature in the parametric direction.
    L = b(np.linspace(0, 1, 13), 2) / ((k - 3) ** 2)
    H = B.T @ B + damp * (L.T @ L)
    X = np.zeros((k, m))
    X[0, 0] = X[-1, -1] = 1.0
    X[1:-1] = np.linalg.solve(H[1:-1, 1:-1], (B.T - H @ X)[1:-1])
    return (X + X[::-1, ::-1]) / 2


def transform(X, p, Y=None):
    if Y is None:
        Y = X
    return np.einsum("ij,pjkc,lk->pilc", X, p, Y, optimize=True)


def adj(q):
    e, idx, c = edges(q)
    rim = np.unique(e[c == 1])
    sz = q.max() + 1
    i, j = e.T
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(sz, sz)).tocsr()
    A = A + A.T
    M = diags(1 / (A @ np.ones(sz))) @ A
    return M, rim


def fit(p, g, k, damp, smooth):
    q = gridquads(g).reshape(-1, 4)
    A, rim = adj(q)
    original = p.copy()
    for i in range(smooth):
        p = 0.35 * p + 0.65 * (A @ p)
        p[rim] = original[rim]
    # Compensate for most of the shrinkage while leaving creases regularised.
    u = original - p
    p += 0.86 * (0.4 * (A @ u) + 0.6 * u)
    p[rim] = original[rim]
    X = matrix(g.shape[1], k, damp)
    ctrl = transform(X, p[g])
    return ctrl


def layout(ctrl, g):
    c = np.stack([ctrl[:, 0], ctrl[:, -1], ctrl[:, :, 0], ctrl[:, :, -1]], axis=1).reshape(
        -1, ctrl.shape[1], 3
    )
    i = np.stack([g[:, 0], g[:, -1], g[:, :, 0], g[:, :, -1]], axis=1).reshape(-1, g.shape[1])
    d = i[:, 0] > i[:, -1]
    i[d] = i[d, ::-1]
    c[d] = c[d, ::-1]
    _, idx, count = np.unique(i[:, [0, -1]], axis=0, return_inverse=True, return_counts=True)
    where = np.argsort(idx)
    b = np.cumsum(count)
    r = b[count == 2]
    if count.max() > 2:
        raise ValueError("non-manifold seam")
    if np.max(norm(c[where[r - 1]] - c[where[r - 2]])) > 1e-8:
        raise ValueError("discontinuous spline seam")
    return c[where[b[count == 1] - 1]]


def sample(ctrl, g, res):
    b = basis(ctrl.shape[1])
    q = np.linspace(0, 1, res + 1)
    B = b(q)
    C = b(q, 1)
    x = transform(B, ctrl)
    u = transform(C, ctrl, B)
    v = transform(B, ctrl, C)
    d = norm(np.cross(unit(u), unit(v)))
    if not np.isfinite(d).all() or d.min() < 0.03:
        raise ValueError("singular spline mapping")
    g = g[:, :: g.shape[1] - 1, :: g.shape[1] - 1]
    # Indexing is topological and never inferred from spatial proximity.
    r = np.zeros((g.max() + 1, 3))
    while g.shape[1] < res + 1:
        r, g = refine(r, g)
    if g.shape[1] != res + 1:
        raise ValueError("expected power of two")
    r[g] = x
    return r, g


def accumulate(d, y, v, f, ids, A, rev):
    # Closest triangle coordinates define how a point-to-surface residual acts on the sample grid.
    ij = f[ids]
    a, b, c = v[ij].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    scale = (n * n).sum(1)
    W = np.column_stack(
        [
            np.einsum("ij,ij->i", np.cross(b - y, c - y), n) / scale,
            np.einsum("ij,ij->i", np.cross(c - y, a - y), n) / scale,
        ]
    )
    W = np.maximum(np.c_[W, 1 - W.sum(1)], 0)
    err = rev - y
    # Remote data points are weighted more to recover concavities lost in one-way projection.
    w = W * np.maximum(0.016, np.minimum(np.sqrt(d), 0.7))[:, None] ** 1.4
    M = coo_matrix(
        (w.ravel(), (ij.ravel(), np.repeat(np.arange(len(d)), 3))), shape=(len(v), len(d))
    ).tocsr()
    count = (M @ np.ones(len(d)))[:, None]
    z = M @ err
    for k in range(3):
        z = 0.35 * z + 0.65 * (A @ z)
        count = 0.35 * count + 0.65 * (A @ count)
    return z / (count + 0.001)


def seamfit(C, g, iters=80):
    k = C.shape[1]

    # Number the tensor poles, weld both copies of each shared edge by topology.
    def stripe(c, r):
        return np.stack([c[:, r], c[:, -1 - r], c[:, :, r], c[:, :, -1 - r]], axis=1).reshape(
            -1, c.shape[1]
        )

    num = np.arange(np.prod(C.shape[:3])).reshape(C.shape[:3])
    i = stripe(g, 0)
    boundary = stripe(num, 0)
    inner = stripe(num, 1)
    flip = i[:, 0] > i[:, -1]
    for a in (boundary, inner, i):
        a[flip] = a[flip, ::-1]
    _, idx, count = np.unique(i[:, [0, -1]], axis=0, return_inverse=True, return_counts=True)
    where = np.argsort(idx)
    end = np.cumsum(count)
    r = end[count == 2]
    left = where[r - 1]
    right = where[r - 2]
    # Corners use identical samples and do not move.
    corner = np.zeros(num.size, dtype=bool)
    corner[boundary[:, [0, -1]]] = True
    fixed = corner.copy()
    fixed[boundary[where[end[count == 1] - 1]]] = True
    T = boundary[left]
    J = inner[left]
    K = inner[right]
    P = C.reshape(-1, 3).copy()
    P[boundary[right]] = P[T]
    # Consecutive port segments share a tangent in the same fitted end plane.
    rim = boundary[where[end[count == 1] - 1]]
    ids = rim[:, [0, -1]].ravel()
    handles = rim[:, [1, -2]].ravel()
    _, arrays, counts = np.unique(
        i[where[end[count == 1] - 1]][:, [0, -1]].ravel(), return_inverse=True, return_counts=True
    )
    if not np.all(counts == 2):
        raise ValueError("non-manifold port curve")
    order = np.argsort(arrays).reshape(-1, 2)
    ij = handles[order]
    z = P[ids[order[:, 0]]]
    a, b = P[ij[:, 0]] - z, P[ij[:, 1]] - z
    v = unit(unit(a) - unit(b))
    P[ij[:, 0]] = z + v * norm(a)[:, None]
    P[ij[:, 1]] = z - v * norm(b)[:, None]
    b = basis(k)
    u = np.linspace(0, 1, 17)
    B = b(u)
    D = b(u, 1)
    pinv = np.linalg.solve(B.T @ B + 0.008 * np.eye(k), B.T)

    def ev(B, P):
        return np.einsum("ij,pjk->pik", B, P, optimize=True)

    scale = np.bincount(np.r_[J.ravel(), K.ravel()], minlength=len(P))
    scale = np.maximum(1, scale[:, None])
    for _ in range(iters):
        tangent = unit(ev(D, P[T]))

        def perpen(A):
            h = ev(B, P[A] - P[T])
            return h - (h * tangent).sum(2, keepdims=True) * tangent

        a, b = perpen(J), perpen(K)
        target = unit(unit(a) - unit(b))

        grad = np.zeros_like(P)
        for ids, delta in [
            (J, norm(a)[:, :, None] * target - a),
            (K, -norm(b)[:, :, None] * target - b),
        ]:
            np.add.at(grad, ids.ravel(), ev(pinv, delta).reshape(-1, 3))
        grad /= scale
        grad[fixed] = 0
        z = (grad[T] + grad[boundary[right]]) * 0.5
        grad[T] = z
        grad[boundary[right]] = z
        P += 0.86 * grad
    return P.reshape(C.shape)


def percent(d):
    return {
        k: float(v)
        for k, v in zip(["median", "p95", "p99", "max"], np.percentile(d, [50, 95, 99, 100]))
    }


def continuity(ctrl, g):
    b = basis(ctrl.shape[1])
    u = np.linspace(0, 1, 21)
    B = b(u)
    D = b(u, 1)
    N = unit(np.cross(transform(D, ctrl, B), transform(B, ctrl, D)))
    c = np.stack([N[:, 0], N[:, -1], N[:, :, 0], N[:, :, -1]], axis=1).reshape(-1, len(u), 3)
    i = np.stack([g[:, 0], g[:, -1], g[:, :, 0], g[:, :, -1]], axis=1).reshape(-1, g.shape[1])
    d = i[:, 0] > i[:, -1]
    i[d] = i[d, ::-1]
    c[d] = c[d, ::-1]
    _, idx, count = np.unique(i[:, [0, -1]], axis=0, return_inverse=True, return_counts=True)
    where = np.argsort(idx)
    b = np.cumsum(count)
    r = b[count == 2]
    angle = np.degrees(np.arccos(np.clip(np.sum(c[where[r - 1]] * c[where[r - 2]], axis=2), -1, 1)))

    return percent(angle)


def details(ctrl, g, ref, res):
    ang = continuity(ctrl, g)
    p, h = sample(ctrl, g, res)
    f = as_tri(gridquads(h).reshape(-1, 4))
    if len(cgal.remesh_self_intersections(p, f, detect_only=True, first_only=True)[2]):
        raise ValueError("self-intersecting fitted surface")
    v, t, tree = ref.points, ref.triangles, ref.tree
    ids = np.unique(t)
    d, nearest, y = igl.point_mesh_squared_distance(v[ids], p, f)
    # Distance from the reference vertices to the analytic splines by Newton projection.
    # Initialise uv with the nearest sampled triangle barycentric coordinates.
    a, b, c = p[f[nearest]].transpose(1, 0, 2)
    N = np.cross(b - a, c - a)
    w = (N * N).sum(1)
    B = (np.cross(y - a, c - a) * N).sum(1) / w
    C = (np.cross(b - a, y - a) * N).sum(1) / w
    local = nearest // 2
    patch = local // (res * res)
    u = (local // res) % res
    z = local % res
    uv = (
        np.column_stack(
            [u + np.where(nearest % 2 == 0, B + C, B), z + np.where(nearest % 2 == 0, C, B + C)]
        )
        / res
    )
    spline = basis(ctrl.shape[1])
    X = v[ids]

    def evaluate(U, V):
        return np.einsum("ni,nijc,nj->nc", U, ctrl[patch], V, optimize=True)

    for j in range(5):
        U, V = spline(uv[:, 0]), spline(uv[:, 1])
        P = evaluate(U, V)
        A = evaluate(spline(uv[:, 0], 1), V)
        B = evaluate(U, spline(uv[:, 1], 1))
        D = X - P
        N = np.cross(A, B)
        w = (N * N).sum(1)
        h1 = (np.cross(D, B) * N).sum(1) / w
        h2 = (np.cross(A, D) * N).sum(1) / w
        uv = np.clip(uv + np.c_[h1, h2], 0, 1)
    P = evaluate(spline(uv[:, 0]), spline(uv[:, 1]))
    err = norm(X - P)
    back = np.sqrt(tree.squared_distance(v, t, p)[0])
    return dict(
        patches=len(ctrl),
        vertices=len(X),
        surface_samples=len(p),
        stl_to_fit_mm=percent(err),
        rms_mm=float(np.mean(err**2) ** 0.5),
        fit_to_stl_mm=percent(back),
        seam_normal_angle_deg=ang,
    )


def reconstruct(p, g, ref):
    """Prefer the fully corrected surface. Back off if correction folds a patch."""
    q = gridquads(g).reshape(-1, 4)
    A, rim = adj(q)
    f = as_tri(q)
    pts, tri, tree = ref.points, ref.triangles, ref.tree
    target = np.vstack([pts[np.unique(tri)], pts[tri].mean(1)])
    orig = p.copy()
    candidates = []
    for step in range(5):
        ctrl = fit(p, g, 6, 0.001, 4)
        candidates.append(ctrl)
        if step == 4:
            break
        # At resolution eight the sample indices match the three refinement passes.
        try:
            v, _ = sample(ctrl, g, 8)
        except ValueError:
            break
        d, ids, y = igl.point_mesh_squared_distance(target, v, f)
        forward = tree.squared_distance(pts, tri, v)[2] - v
        delta = 0.45 * forward + 0.62 * accumulate(d, y, v, f, ids, A, target)
        u = p + delta - orig
        p = orig + 0.72 * u + 0.28 * (A @ u)
        p[rim] = orig[rim]
    error = "no feasible surface"
    for step in reversed(range(len(candidates))):
        try:
            ctrl = seamfit(candidates[step], g)
            boundary = layout(ctrl, g)
            result = details(ctrl, g, ref, 16)
            if result["seam_normal_angle_deg"]["max"] > 60:
                raise ValueError("folded patch seam")
            return ctrl, boundary, dict(result, correction_steps=step)
        except ValueError as exc:
            error = str(exc)
    raise ValueError(f"{error}, try a smaller --patch-size")
