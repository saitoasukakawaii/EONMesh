"""Conservative transfer on two triangulations of the same piecewise-planar surface."""

from dataclasses import dataclass

import numpy as np

from .collision import check_intersections
from .lumen_path import _boxes, _candidates

_MASS = (np.eye(3) + np.ones((3, 3))) / 12
_EPS = np.finfo(float).eps


def _real(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"expected finite real {name}")
    return a.astype(float, copy=False)


def _trace(x, tri, name):
    p, t = _real(x, name), np.asarray(tri)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or t.ndim != 2
        or t.shape[1] != 3
        or not len(t)
        or t.dtype.kind not in "iu"
        or t.min() < 0
        or t.max() >= len(p)
        or len(np.unique(t)) != len(p)
    ):
        raise ValueError(f"expected compact {name} triangle connectivity")
    t = t.astype(np.int64)
    edges = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, inv, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    signs = np.bincount(inv.ravel(), np.where(edges[:, 0] < edges[:, 1], 1, -1))
    if (counts > 2).any() or (np.abs(signs) > 1).any():
        raise ValueError(f"inconsistent {name} orientation or nonmanifold edge")
    x = p[t]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    a = np.linalg.norm(n, axis=1)
    if not np.isfinite(a).all() or np.any(a <= 256 * _EPS * np.ptp(x, axis=1).max(axis=1) ** 2):
        raise ValueError(f"degenerate {name} triangle")
    check_intersections(p, t, name)
    return p, t, x, a / 2, n / a[:, None]


def _clip(fs):
    """Vertices in simultaneous barycentric coordinates (fluid, solid)."""
    poly = np.hstack((np.eye(3), fs))
    for axis in range(3, 6):
        keep = poly[:, axis] >= 0
        if keep.all():
            continue
        if not keep.any():
            return None
        q = []
        for i, b in enumerate(poly):
            a = poly[i - 1]
            if keep[i - 1] != keep[i]:
                t = a[axis] / (a[axis] - b[axis])
                cut = a + t * (b - a)
                cut[axis] = 0.0
                q.append(cut)
            if keep[i]:
                q.append(b)
        if len(q) < 3:
            return None
        poly = np.asarray(q)
    return poly


def _overlap(f, s, dual, area):
    """Cross mass, areas and paired barycentric coordinates of each triangle."""
    uv = (f - s[0]) @ dual
    fs = np.column_stack((1 - uv.sum(axis=1), uv))
    fs[np.abs(fs) < 64 * _EPS] = 0.0
    # A single shared edge or point has zero measure.
    if (fs.max(axis=0) <= 0).any():
        return None
    poly = _clip(fs)
    if poly is None:
        return None
    u, v = poly[1:-1, 1:3] - poly[0, 1:3], poly[2:, 1:3] - poly[0, 1:3]
    ar = area * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    if ar.min() < -256 * _EPS * area:
        raise ValueError("invalid common refinement orientation")
    matrix = np.zeros((3, 3))
    pieces = []
    for i, w in enumerate(ar):
        if w > 0:
            tri = poly[[0, i + 1, i + 2]]
            pieces.append(tri)
            matrix += w * (tri[:, :3].T @ _MASS @ tri[:, 3:])
    if not matrix.any():
        return None
    return matrix, ar[ar > 0], np.asarray(pieces)


def _sparse(rows, cols, blocks, shape):
    from scipy.sparse import coo_matrix

    i, j = np.broadcast_arrays(rows[:, :, None], cols[:, None, :])
    result = coo_matrix((np.ravel(blocks), (i.ravel(), j.ravel())), shape=shape).tocsr()
    result.eliminate_zeros()
    result.sort_indices()
    return result


def _fields(v, n, name):
    a = _real(v, name)
    if a.ndim not in (2, 3) or a.shape[-2:] != (n, 3) or a.size == 0:
        raise ValueError(f"{name} must have shape ({n},3) or (frames,{n},3)")
    return a


@dataclass(frozen=True)
class Mortar:
    """P1 consistent trace mass projection and its negative work adjoint."""

    fluid: np.ndarray
    solid: np.ndarray
    ft: np.ndarray
    st: np.ndarray
    area: np.ndarray
    mass: object
    cross: object
    factor: object
    audit: dict

    def primal(self, values):
        v = _fields(values, len(self.solid), "solid values")
        return (
            np.stack([self.factor.solve(self.cross @ x) for x in v])
            if v.ndim == 3
            else self.factor.solve(self.cross @ v)
        )

    def reaction(self, forces):
        v = _fields(forces, len(self.fluid), "fluid forces")

        def solve(x):
            return -(self.cross.T @ self.factor.solve(x, trans="T"))

        return np.stack([solve(x) for x in v]) if v.ndim == 3 else solve(v)

    def nodal_forces(self, traction):
        t = _fields(traction, len(self.ft), "fluid face traction")

        def integrate(x):
            force = np.zeros_like(self.fluid)
            np.add.at(force, self.ft, x[:, None, :] * self.area[:, None, None] / 3)
            return force

        return np.stack([integrate(x) for x in t]) if t.ndim == 3 else integrate(t)

    def apply(self, displacement, forces):
        """Test total force, reference moment, work, and the weak displacement residual."""
        us = _fields(displacement, len(self.solid), "solid displacement")
        ff = _fields(forces, len(self.fluid), "fluid forces")
        if us.shape[:-2] != ff.shape[:-2]:
            raise ValueError("displacement and force frames differ")
        uf, fs = self.primal(us), self.reaction(ff)
        origin = self.fluid.mean(axis=0)
        size = np.ptp(self.fluid, axis=0).max()
        rows = []
        for a, b, c, d in zip(
            *(q.reshape(-1, *q.shape[-2:]) for q in (us, uf, ff, fs)), strict=True
        ):
            balance = c.sum(axis=0) + d.sum(axis=0)
            torque = np.cross(self.fluid - origin, c).sum(axis=0) + np.cross(
                self.solid - origin, d
            ).sum(axis=0)
            work = float((a * d).sum() + (b * c).sum())
            force_scale = float(np.linalg.norm(c, axis=1).sum() + np.linalg.norm(d, axis=1).sum())
            motion_scale = max(float(abs(a).max()), float(abs(b).max()))
            residual = np.linalg.norm(self.mass @ b - self.cross @ a)

            def relative(err, scale):
                return float(err / max(scale, np.finfo(float).tiny))

            maximum = max(
                relative(np.linalg.norm(balance), force_scale),
                relative(np.linalg.norm(torque), force_scale * size),
                relative(abs(work), force_scale * motion_scale),
                relative(residual, self.area.sum() * motion_scale),
            )
            if (
                not np.isfinite(
                    [work, force_scale, motion_scale, maximum, residual, *balance, *torque]
                ).all()
                or maximum > 1e-9
            ):
                raise ValueError("interface force, torque, virtual work or displacement imbalance")
            rows.append(
                dict(
                    force_residual_N=balance.tolist(),
                    moment_residual_Nm=torque.tolist(),
                    work_residual_J=work,
                    max_relative_error=maximum,
                )
            )
        return uf, fs, rows


def _common_refinement(first, second, max_pairs, consume, *, opposite):
    """Walk coplanar overlaps, checking orientation and coverage on both sides."""
    if type(max_pairs) is not int or max_pairs < 1:
        raise ValueError("invalid candidate pair budget")
    p, _, x, af, nf = first
    q, _, y, ass, ns = second
    scale = float(max(np.ptp(p, axis=0).max(), np.ptp(q, axis=0).max()))
    tol = 2e-11 * scale
    # Construct stable dual vectors via oriented cross products.
    dual = np.stack((np.cross(y[:, 2] - y[:, 0], ns), np.cross(ns, y[:, 1] - y[:, 0])), axis=2) / (
        2 * ass[:, None, None]
    )
    lo, hi = y.min(axis=1) - tol, y.max(axis=1) + tol
    tree = _boxes(lo, hi, np.arange(len(y)))
    fa, sa = np.zeros_like(af), np.zeros_like(ass)
    pairs = positive = 0
    for i, tri in enumerate(x):
        ids = np.asarray(
            sorted(_candidates(tree, tri.min(axis=0), tri.max(axis=0), lo, hi)), dtype=int
        )
        pairs += len(ids)
        if pairs > max_pairs:
            raise ValueError("candidate interface pair budget exceeded")
        mask = np.abs((y[ids] - tri[0]) @ nf[i]).max(axis=1) <= tol
        ids = ids[mask]
        for j in ids:
            if np.max(np.abs((tri - y[j, 0]) @ ns[j])) > tol:
                continue
            overlap = _overlap(tri, y[j], dual[j], af[i])
            if overlap is None:
                continue
            m, weights, pieces = overlap
            area = m.sum()
            if area < 128 * _EPS * min(af[i], ass[j]):
                continue
            if np.linalg.norm(nf[i] - (-ns[j] if opposite else ns[j])) > 1e-8:
                if opposite:
                    raise ValueError("interface outward normals must be opposite")
                raise ValueError("wall traces must have matching outward normals")
            consume(i, j, m, weights, pieces)
            positive += 1
            fa[i] += area
            sa[j] += area
    err = max(np.abs(fa / af - 1).max(), np.abs(sa / ass - 1).max())
    if err > 1e-9 or not np.isfinite(err) or not positive:
        raise ValueError(f"noncoincident interface traces, worst face coverage error {err:.6g}")
    return dict(
        overlapping_pairs=positive,
        candidate_pairs=pairs,
        max_face_coverage_error=float(err),
    )


def assemble(fluid_points, fluid_triangles, solid_points, solid_triangles, *, max_pairs=2_000_000):
    """Assemble once for repeated FSI transfers. Both traces use outward winding."""
    from scipy.sparse.linalg import splu

    first = _trace(fluid_points, fluid_triangles, "fluid")
    second = _trace(solid_points, solid_triangles, "solid")
    p, f, _, af, _ = first
    q, s = second[:2]
    left, right, blocks = [], [], []

    def collect(i, j, matrix, _weights, _pieces):
        left.append(i)
        right.append(j)
        blocks.append(matrix)

    audit = _common_refinement(first, second, max_pairs, collect, opposite=True)
    scale = float(max(np.ptp(p, axis=0).max(), np.ptp(q, axis=0).max()))
    mass = _sparse(f, f, af[:, None, None] * _MASS, (len(p), len(p)))
    cross = _sparse(f[left], s[right], blocks, (len(p), len(q)))
    factor = splu(mass.tocsc())
    origin = p.mean(axis=0)

    def basis(z):
        return np.column_stack((np.ones(len(z)), (z - origin) / scale))

    patch = float(np.abs(factor.solve(cross @ basis(q)) - basis(p)).max())
    if not np.isfinite(patch) or patch > 1e-9:
        raise ValueError("affine interface patch test failed")
    info = dict(
        fluid_nodes=len(p),
        solid_nodes=len(q),
        fluid_faces=len(f),
        solid_faces=len(s),
        area_m2=float(af.sum()),
        **audit,
        affine_patch_error=patch,
    )
    return Mortar(p, q, f, s, af, mass, cross, factor, info)
