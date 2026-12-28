"""Volume-preserving interface fairing in the voxel-index frame.

A displacement on occupied lattice points extends by zero to the full
Freudenthal triangulation. Each Jacobian column there is one axial edge
difference. The sum of the three squared column bounds controls the global
Lipschitz constant, including across gaps and the unoccupied exterior.
"""

import numpy as np

from .ale_motion import segment_minimum
from .quality import _metrics


def components(ijk, labels):
    """Face-connected source components, including disconnected islands of one ID."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    dims = ijk.max(axis=0) + 2
    keys = np.ravel_multi_index(ijk.T, dims)
    links = []
    for axis in range(3):
        target = np.ravel_multi_index((ijk + np.eye(3, dtype=int)[axis]).T, dims)
        j = np.minimum(np.searchsorted(keys, target), len(keys) - 1)
        i = np.flatnonzero((keys[j] == target) & (labels[j] == labels))
        links.append(np.stack((i, j[i])))
    a, b = np.hstack(links)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(keys),) * 2)
    return connected_components(graph, directed=False)[1]


def _differences(grid):
    """All unit edges incident to an occupied corner, with zero ghost values."""
    x = grid.astype(np.int64) + 1
    dims = x.max(axis=0) + 2
    keys = np.ravel_multi_index(x.T, dims)
    order = np.argsort(keys)
    lookup = keys[order]
    data = []
    for v in np.eye(3, dtype=int):
        target = np.ravel_multi_index((x + v).T, dims)
        idx = np.minimum(np.searchsorted(lookup, target), len(x) - 1)
        i = np.flatnonzero(lookup[idx] == target)
        j = order[idx[i]]
        # A vertex missing either axial neighbor also bounds an edge to zero.
        exterior = np.flatnonzero(np.bincount(np.r_[i, j], minlength=len(x)) < 2)
        data.append((i, j, exterior))
    return data


def bound(displacement, edges):
    total = 0.0
    norm2 = np.einsum("ij,ij->i", displacement, displacement)
    for a, b, out in edges:
        v = displacement[a] - displacement[b]
        total += max(np.einsum("ij,ij->i", v, v).max(initial=0.0), norm2[out].max(initial=0.0))
    return float(np.sqrt(total))


def _junctions(n, faces, owner, other):
    # A change of incident ordered region pair is a triple line or an endpoint.
    idx = faces.ravel()
    lo = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(n, -1, dtype=np.int64)
    encoded = (owner.astype(np.int64) << 32) + other.astype(np.int64)
    np.minimum.at(lo, idx, np.repeat(encoded, 3))
    np.maximum.at(hi, idx, np.repeat(encoded, 3))
    return (hi >= 0) & (lo != hi)


def _relaxation(n, quad, edges):
    from scipy.sparse import coo_matrix

    side = np.unique(
        np.sort(np.stack((quad, np.roll(quad, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1), axis=0
    )
    surf = np.zeros(n, bool)
    surf[side] = True
    src, dst = [side.ravel()], [side[:, ::-1].ravel()]
    for a, b, _ in edges:
        for i, j in ((a, b), (b, a)):
            take = ~surf[i]
            src.append(i[take])
            dst.append(j[take])
    i, j = np.concatenate(src), np.concatenate(dst)
    w = np.bincount(i, minlength=n)
    if w.min() == 0:
        raise ValueError("isolated voxel mesh point")
    return coo_matrix((1.0 / w[i], (i, j)), shape=(n, n)).tocsr()


def _surface(triangles, spacing):
    p, q, r = (triangles * spacing).transpose(1, 0, 2)
    return float(0.5 * np.linalg.norm(np.cross(q - p, r - p), axis=1).sum())


class Constraints:
    """One signed volume equation per connected component of one material."""

    def __init__(self, n, faces, cells, parts, locked):
        self.n = n
        self.locked = locked
        self.volumes = np.bincount(parts) / 6
        inside = faces.neighbors >= 0
        self.tri = np.vstack((faces.faces, faces.faces[inside, ::-1]))
        self.ids = np.r_[parts[faces.owners], parts[faces.neighbors[inside]]]
        self.rows = np.repeat(self.ids, 9)
        self.cols = (3 * self.tri.ravel()[:, None] + np.arange(3)).ravel()
        self.centers = cells

    def _normal(self, x):
        a, b, c = x[self.tri.T]
        return np.cross(b - a, c - a) / 6

    def residual(self, x, normals):
        # Use a nearby origin on each component to reduce cancellation.
        val = np.einsum("ij,ij->i", x[self.tri[:, 0]] - self.centers[self.ids], normals)
        return np.bincount(self.ids, weights=val, minlength=len(self.volumes)) - self.volumes

    def project(self, x):
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import lsmr

        for _ in range(7):
            normal = self._normal(x)
            residual = self.residual(x, normal)
            if np.max(np.abs(residual) / self.volumes) <= 2e-12:
                return True
            coeff = np.repeat(normal, 3, axis=0)
            coeff[self.locked[self.tri.ravel()]] = 0
            g = coo_matrix(
                (coeff.ravel(), (self.rows, self.cols)), shape=(len(residual), self.n * 3)
            ).tocsr()
            # Newton correction orthogonal to the volume-constraint tangent space.
            if len(residual) <= 64:
                gram = (g @ g.T).toarray()
                step = g.T @ np.linalg.lstsq(gram, residual, rcond=1e-13)[0]
            else:
                step = lsmr(g, residual, atol=1e-13, btol=1e-13, maxiter=256)[0]
            if not np.isfinite(step).all() or not np.any(step):
                return False
            x -= step.reshape(-1, 3)
        return False


def fit(grid, cells, regions, analysis, quad, parts, locked, spacing_mm, cfg):
    """Constrain every accepted step, then recheck in physical coordinates."""
    x0 = grid.astype(float)
    inside = analysis.neighbors >= 0
    other = np.where(inside, regions[analysis.neighbors], 0)
    junction = _junctions(len(grid), analysis.faces, regions[analysis.owners], other)
    fixed = locked | junction
    diff = _differences(grid)
    average = _relaxation(len(grid), quad, diff)
    representatives = np.unique(parts, return_index=True)[1]
    cons = Constraints(len(grid), analysis, x0[cells[representatives, 0]], parts, fixed)
    faces = analysis.faces
    areas = [_surface(x0[faces], spacing_mm)]
    x = x0.copy()
    for _ in range(cfg["iterations"]):
        delta = cfg["relaxation"] * (average @ x - x)
        delta[fixed] = 0
        if np.abs(delta).max() < 1e-12:
            break
        for j in range(12):
            q = x + delta * (0.5**j)
            if not cons.project(q):
                continue
            u = q - x0
            if np.linalg.norm(u, axis=1).max() > cfg["max_shift_vox"] or bound(u, diff) > 0.98:
                continue
            area = _surface(q[faces], spacing_mm)
            if area >= areas[-1] * (1 - 1e-12):
                continue
            v, m = _metrics(q * spacing_mm, cells)
            if (
                m.min() < cfg["min_mean_ratio"]
                or v.min() * 6 < np.prod(spacing_mm) * cfg["min_jacobian"]
            ):
                continue
            J, _ = segment_minimum(x0, q, cells, np.full(len(cells), 1 / 6))
            if J.min() < cfg["min_jacobian"]:
                continue
            x = q
            areas.append(area)
            break
        else:
            break
    return (
        x - x0,
        fixed,
        dict(
            locked_nodes=int(fixed.sum()),
            junction_nodes=int(junction.sum()),
            steps=len(areas) - 1,
            area_mm2=areas,
            displacement_lipschitz_bound=bound(x - x0, diff),
        ),
    )
