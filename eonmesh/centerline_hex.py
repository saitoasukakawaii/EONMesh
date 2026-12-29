"""Generate conforming vascular Hex8 meshes from a closed STL and sampled centerlines.

The auxiliary simplicial complex is never exported. A single shared midpoint/centroid
registry makes the four hexes in each macrocell conform with every neighbouring
macrocell and with all wall columns. All construction coordinates are in mm.
"""

import csv
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .config import WALL


def norm(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x))


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1.0e-20)


def normals(v, f):
    a, b, c = v[f.T]
    return np.cross(b - a, c - a)


def unique(rows):
    x = np.ascontiguousarray(np.sort(rows, axis=1), dtype=np.int32)
    key = x.view(np.dtype((np.void, x.itemsize * x.shape[1]))).ravel()
    _, ix, rev, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    return x[ix], rev.ravel().astype(np.int32), cnt


def load_stl(path):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOGeometry import vtkSTLReader

    r = vtkSTLReader()
    r.SetFileName(str(path))
    r.Update()
    d = r.GetOutput()
    if not d.GetNumberOfPolys():
        raise ValueError("No STL triangles")
    v = vtk_to_numpy(d.GetPoints().GetData()).astype(float)
    f = vtk_to_numpy(d.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int32)
    if not np.isfinite(v).all() or (norm(normals(v, f)) <= 0).any():
        raise ValueError("Invalid STL coordinates or faces")
    import igl

    if not igl.is_edge_manifold(f)[0] or len(igl.boundary_facets(f)[0]):
        raise ValueError("Need a closed manifold with planar caps")
    if np.einsum("ij,ij->", normals(v, f), v[f[:, 0]]) < 0:
        f = f[:, [0, 2, 1]].copy()
    return v, f


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def inputs(lines, ports):
    rows = read_csv(lines)
    xyz = ["x_mm", "y_mm", "z_mm"]
    data = np.array([[float(row[k]) for k in xyz + ["wall_distance_mm"]] for row in rows])
    names = np.array([row["curve"] for row in rows])
    boundaries = sorted(read_csv(ports), key=lambda r: int(r["port_id"]))
    caps = np.array(
        [
            [float(row[k]) for k in xyz + ["outward_nx", "outward_ny", "outward_nz", "area_mm2"]]
            for row in boundaries
        ]
    )
    if (
        len(boundaries) < 2
        or [int(r["port_id"]) for r in boundaries] != list(range(len(caps)))
        or not np.isfinite(caps).all()
        or np.any(caps[:, 6] <= 0)
        or np.any(abs(norm(caps[:, 3:6]) - 1) > 1.0e-5)
    ):
        raise ValueError("Expected numbered planar ports P0, P1, ... with unit normals")
    if len(data) < 2 or not np.isfinite(data).all() or np.min(data[:, 3]) <= 0:
        raise ValueError("Need centerline points with positive wall clearance")
    for i, cap in enumerate(caps):
        matches = [j for j, r in enumerate(rows) if int(r["port_id"]) == i]
        if not matches or np.max(norm(data[matches, :3] - cap[:3])) > 0.05:
            raise ValueError(f"Centerline does not terminate on P{i}")
    return data, names, caps


def label_caps(v, f, caps):
    tags = np.full(len(f), WALL, np.int32)
    for j, row in enumerate(caps):
        d = v - row[:3]
        inside = (abs(d @ row[3:6]) < 1.0e-4) & (norm(d) < 1.8 * np.sqrt(row[6] / np.pi))
        mask = inside[f].all(1)
        if (
            np.any(tags[mask] != WALL)
            or abs(norm(normals(v, f[mask])).sum() * 0.5 / row[6] - 1) > 0.01
        ):
            raise ValueError(f"Check cap P{j} area/plane or units")
        tags[mask] = [1, 2][j] if j < 2 else 98 + j
    return tags


def rim_ids(n, f, tags):
    rim = np.zeros(n, np.int32)
    wall = np.zeros(n, bool)
    wall[f[tags == WALL]] = True
    for tag in np.unique(tags):
        if tag != WALL:
            rim[f[tags == tag]] = tag
    rim[~wall] = 0
    return rim


def connectivity(n, f):
    a = f.ravel()
    b = f[:, [1, 2, 0]].ravel()
    m = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    return m.multiply(1.0 / np.maximum(1, m.sum(axis=1).A.ravel())[:, None]).tocsr()


def vertex_normals(v, f):
    a = unit(normals(v, f))
    return unit(
        np.stack(
            [sum(np.bincount(col, weights=y, minlength=len(v)) for col in f.T) for y in a.T], axis=1
        )
    )


def size_field(v, f, tags, data, names, caps, size, local):
    # Use the radius of the nearest centerline sample and refine each connector
    # throughout its length. Two graph diffusion sweeps grade changes at junctions.
    _, j = cKDTree(data[:, :3]).query(v, workers=4)
    h = np.clip(0.31 * data[j, 3], 0.55 * size, size)
    links = np.char.startswith(names, "link")
    if links.any():
        d, _ = cKDTree(data[links, :3]).query(v, workers=4)
        h = np.minimum(h, local + np.maximum(d - 5.0, 0) * 0.14)
    for row in caps:
        r = np.sqrt(row[6] / np.pi)
        d = norm(v - row[:3])
        h = np.minimum(h, np.maximum(0.48, r * 0.15) + np.maximum(d - r, 0) * 0.23)
    # Limit loss of thin folds and tear rims using normal variation on the input wall.
    wall = f[tags == WALL]
    N = vertex_normals(v, wall)
    g = connectivity(len(v), f)
    smooth = g @ (g @ N)
    # Resolve close opposing sheets on either side of the intimal flap.
    tree = cKDTree(v)
    for shift in (-0.82, 0.82):
        _, near = tree.query(v + N * shift, workers=4)
        sel = (N * N[near]).sum(1) < -0.4
        h[sel] = np.minimum(h[sel], 0.58)
    curv = np.sqrt(np.maximum(0, 1 - norm(smooth) ** 2))
    near_cap = np.zeros(len(v), bool)
    near_cap[f[tags != WALL]] = True
    curv[g @ (g @ near_cap.astype(float)) > 0] = 0
    h = np.minimum(h, np.clip(0.22 / (curv + 0.001), 0.47, size))
    for _ in range(3):
        h = np.minimum(h, 1.04 * (g @ h))
    return h


def coarsen(v, f, tags, h, passes, wd):
    rim = rim_ids(len(v), f, tags)
    with (wd / "tri.bin").open("wb") as stream:
        for a in [
            np.array([len(v), len(f), passes], "<i4"),
            v.astype("<f8", copy=False),
            f.astype("<i4", copy=False),
            h.astype("<f8", copy=False),
            tags,
            rim,
        ]:
            a.tofile(stream)
    subprocess.run([str(wd / "surface.exe")], cwd=wd, check=True)
    with (wd / "coarse.bin").open("rb") as stream:
        x = np.fromfile(stream, "<f8", v.size).reshape(-1, 3)
        t = np.fromfile(stream, "<i4", f.size).reshape(-1, 3)
        sizes = np.fromfile(stream, "<f8", len(v))
    keep = t[:, 0] >= 0
    ids, rev = np.unique(t[keep], return_inverse=True)
    return x[ids], rev.reshape(-1, 3).astype(np.int32), tags[keep], sizes[ids]


def compile_helper(wd, name="surface"):
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler:
        raise ValueError("Provide a C++17 compiler via CXX or install g++")
    shutil.copyfile(Path(__file__).with_name("hex_" + name + ".cpp"), wd / "surface.cpp")
    subprocess.run(
        [compiler, "-std=c++17", "-O3", "surface.cpp", "-o", "surface.exe"], cwd=wd, check=True
    )


def cap_tag(j):
    return (1, 2)[j] if j < 2 else 98 + j


def projectors(v, f, tags, caps):
    import igl

    tree = igl.AABB()
    wall = f[tags == WALL].astype(np.int64)
    tree.init(v, wall)
    rings = []
    for j, row in enumerate(caps):
        lines = igl.boundary_facets(f[tags == cap_tag(j)])[0]
        a, b = v[lines.T]
        rings.append((a, b - a, cKDTree((a + b) * 0.5)))

    def project(p, tri, patch):
        q = p.copy()
        rim = rim_ids(len(p), tri, patch)
        ss = np.zeros(len(p), bool)
        ss[tri[patch == WALL]] = True
        ss[rim != 0] = False
        _, idx, target = tree.squared_distance(v, wall, p[ss])
        agree = (
            np.einsum("ij,ij->i", normals(v, wall[idx]), vertex_normals(p, tri[patch == WALL])[ss])
            > 0
        )
        q[np.flatnonzero(ss)[agree]] = target[agree]
        for j, row in enumerate(caps):
            tag = cap_tag(j)
            sel = np.unique(tri[patch == tag])
            q[sel] -= ((q[sel] - row[:3]) @ row[3:6])[:, None] * row[3:6]
            a, u, loc = rings[j]
            sel = np.flatnonzero(rim == tag)
            s = p[sel, None, :]
            ii = loc.query(s[:, 0], k=min(6, len(a)))[1]
            A, U = a[ii], u[ii]
            t = np.clip(((s - A) * U).sum(2) / (U * U).sum(2), 0, 1)
            near = A + t[:, :, None] * U
            q[sel] = near[np.arange(len(s)), norm(near - s).argmin(1)]
        return q

    return project


def remesh(v, f, tags, data, names, caps, size, local, fit=0.30):
    h = size_field(v, f, tags, data, names, caps, size, local)
    project = projectors(v, f, tags, caps)
    with tempfile.TemporaryDirectory(prefix="hexsurf_") as tmp:
        wd = Path(tmp)
        compile_helper(wd)
        p, t, b = relax(v, f, tags, h, project, wd)
        if fit:
            import igl

            tree = igl.AABB()
            face = t.astype(np.int64)
            tree.init(p, face)
            distance = np.sqrt(tree.squared_distance(p, face, v)[0])
            if np.any(distance > fit):
                d = cKDTree(v[distance > fit]).query(v, workers=4)[0]
                h = np.minimum(h, 0.27 + np.maximum(0.0, d - 0.85) * 0.36)
                p, t, b = relax(v, f, tags, h, project, wd)
        return p, t, b


def relax(v, f, tags, h, project, wd):
    p, t, b, h = coarsen(v, f, tags, h, 12, wd)
    for stage in range(5):
        rim = rim_ids(len(p), t, b)
        g = connectivity(len(p), t)
        for _ in range(3):
            offset = g @ p - p
            for tag in np.unique(rim[rim > 0]):
                sel = np.flatnonzero(rim == tag)
                sub = g[sel][:, sel]
                offset[sel] = (sub @ p[sel]) / sub.sum(1).A - p[sel]
            q = project(p + np.clip((h - 0.25) * 2.0, 0.08, 0.72)[:, None] * offset, t, b)
            for _ in range(6):
                bad = (normals(p, t) * normals(q, t)).sum(1) <= 0
                if not bad.any():
                    break
                ids = np.unique(t[bad])
                q[ids] = (p[ids] + q[ids]) * 0.5
            p = q
        if stage < 4:
            p, t, b, h = coarsen(p, t, b, h * 0.96, 1 if stage < 2 else 0, wd)
    return p, t, b


def layer_vectors(p, t, b, caps, depth):
    """Curvature-limited inward offset. Keep each port annulus in its own plane."""
    from scipy.sparse import eye
    from scipy.sparse.linalg import spsolve

    wall = t[b == WALL]
    ids = np.unique(wall)
    g = connectivity(len(p), t)
    V = vertex_normals(p, wall)
    rim = rim_ids(len(p), t, b)
    for _ in range(2):
        V[ids] = unit((V + g @ V)[ids])
        for j, row in enumerate(caps):
            s = rim == cap_tag(j)
            V[s] = unit(V[s] - (V[s] @ row[3:6])[:, None] * row[3:6])
    i = wall.ravel()
    j = wall[:, [1, 2, 0]].ravel()
    reach = 0.46 * norm(p[i] - p[j]) / np.maximum(norm(V[i] - V[j]), 1.0e-9)
    h = np.full(len(p), depth, float)
    np.minimum.at(h, i, reach)
    np.minimum.at(h, j, reach)
    for _ in range(6):
        np.minimum.at(h, i, h[j] + 0.22 * norm(p[i] - p[j]))
        h = np.minimum(h, (g @ h) * 1.03)
    step = V * h[:, None]
    # Harmonic extension to each port interior keeps core boundary conforming.
    free = np.ones(len(p), bool)
    free[ids] = False
    free = np.flatnonzero(free)
    if len(free):
        step[free] = spsolve(eye(len(free), format="csr") - g[free][:, free], (g @ step)[free])
    return step


def fill(p, t, b, size):
    import tetgen

    gen = tetgen.TetGen(p, t, b)
    x, tet, _, mark = gen.tetrahedralize(
        nobisect=True,
        nomergefacet=True,
        quality=True,
        minratio=1.35,
        mindihedral=12.0,
        opt_iterations=6,
        opt_max_flip_level=5,
        fixedvolume=True,
        maxvolume=0.12 * size**3,
        steinerleft=3000000,
    )
    if not np.array_equal(x[: len(p)], p):
        raise ValueError("Core lost boundary vertices")
    f = gen.trifaces
    if len(f) != len(t) or len(unique(np.vstack((f, t)))[0]) != len(t):
        raise ValueError("Core changed protected boundary triangles")
    return x, tet.astype(np.int32)


def optimize(x, tet, p, t, b, *, min_offset_mm=0.):
    fixed = np.zeros(len(x), np.int32)
    fixed[t[b != WALL]] = 1
    wall = t[b == WALL]
    with tempfile.TemporaryDirectory(prefix="hexopt_") as tmp:
        wd = Path(tmp)
        compile_helper(wd, "smooth")
        with (wd / "opt.bin").open("wb") as stream:
            for a in [
                np.array([len(x), len(tet), len(p), len(wall)], "<i4"),
                x,
                tet,
                p,
                wall,
                fixed,
                np.array([min_offset_mm], dtype="<f8"),
            ]:
                a.tofile(stream)
        subprocess.run([str(wd / "surface.exe")], cwd=wd, check=True)
        result = np.fromfile(wd / "move.bin", dtype="<f8").reshape(x.shape)
    return result


def subdivide(x, tet, wall_xyz, tri, tag, heights):
    """Barycentric dual of each tet, with the wall extruded toward the STL."""
    n = len(x)
    nt = len(tet)
    # The same keyed face/edge nodes are shared by neighbouring macro elements.
    pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    opp = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    edge_idx = np.zeros((4, 4), int)
    edge_idx[tuple(pairs.T)] = edge_idx[tuple(pairs[:, ::-1].T)] = np.arange(6)
    edges, ei, ec = unique(
        np.vstack([tet[:, pairs].reshape(-1, 2), tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)])
    )
    ei += n
    fe = ei[6 * nt :].reshape(-1, 3)
    e = ei[: 6 * nt].reshape(-1, 6)
    faces, fi, count = unique(np.vstack([tet[:, opp].reshape(-1, 3), tri]))
    if (count != 2).any():
        raise ValueError("Unmatched internal tetrahedron face")
    fi += n + len(edges)
    tf = fi[: 4 * nt].reshape(-1, 4)
    center = fi[4 * nt :]
    cell = n + len(edges) + len(faces) + np.arange(nt, dtype=np.int32)
    volume = np.empty((4 * nt, 8), np.int32)
    for j, (a, u, v, w) in enumerate([(0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)]):
        volume[j::4] = np.column_stack(
            [
                tet[:, a],
                e[:, edge_idx[a, u]],
                tf[:, w],
                e[:, edge_idx[a, v]],
                e[:, edge_idx[a, w]],
                tf[:, v],
                cell,
                tf[:, u],
            ]
        )
    points = np.vstack([x, x[edges].mean(1), x[faces].mean(1), x[tet].mean(1)])
    q = np.stack(
        [tri, fe, np.broadcast_to(center[:, None], tri.shape), fe[:, [2, 0, 1]]], 2
    ).reshape(-1, 4)
    labels = np.repeat(tag, 3)
    boundary = [q[labels != WALL]]
    markers = [labels[labels != WALL]]
    wall = q[labels == WALL]
    ids, local = np.unique(wall, return_inverse=True)
    local = local.reshape(-1, 4)
    edge = tri[:, [[0, 1], [1, 2], [2, 0]]]
    displ = wall_xyz - x[: len(wall_xyz)]
    shift = np.zeros_like(points)
    shift[: len(wall_xyz)] = displ
    shift[fe] = displ[edge].mean(2)
    shift[center] = displ[tri].mean(1)
    # Directed perimeter edges belong to exactly one planar port.
    rim = rim_ids(len(wall_xyz), tri, tag)
    port_nodes = np.zeros(len(points), np.int32)
    port_nodes[: len(wall_xyz)] = rim
    port_nodes[fe[tag != WALL]] = tag[tag != WALL, None]
    sides = local[:, [[0, 1], [1, 2], [2, 3], [3, 0]]].reshape(-1, 2)
    _, inv, cnt = unique(sides)
    sides = sides[cnt[inv] == 1]
    ports = port_nodes[ids[sides]]
    if (ports[:, 0] != ports[:, 1]).any() or (ports == 0).any():
        raise ValueError("A boundary-layer rim is unlabelled")
    start = points[ids]
    disp = shift[ids]
    coords = [points]
    blocks = [volume]
    layer = [np.zeros(len(volume), np.int32)]
    prev = ids
    offsets = np.r_[0.0, np.cumsum(heights) / sum(heights)]
    for j in range(len(heights)):
        new = len(points) + j * len(ids) + np.arange(len(ids), dtype=np.int32)
        coords.append(start + (1 - offsets[-2 - j]) * disp)
        blocks.append(np.column_stack([prev[local], new[local]]))
        layer.append(np.full(len(wall), len(heights) - j, np.int32))
        boundary.append(np.column_stack([prev[sides], new[sides[:, ::-1]]]))
        markers.append(ports[:, 0])
        prev = new
    boundary.append(prev[local])
    markers.append(np.full(len(wall), WALL, np.int32))
    return (
        np.vstack(coords),
        np.vstack(blocks),
        np.concatenate(layer),
        np.vstack(boundary),
        np.concatenate(markers),
    )


def _core_settings(cfg):
    from .schema import keys, number

    keys(cfg, (), ("passes", "target", "max_edge_fraction", "lock_as_generated"))
    if type(cfg.get("lock_as_generated", False)) is not bool:
        raise ValueError("lock_as_generated must be boolean")
    passes = cfg.get("passes", 3)
    target = number(cfg.get("target", .4), "target")
    fraction = number(cfg.get("max_edge_fraction", .25), "max_edge_fraction")
    if type(passes) is not int or not 1 <= passes <= 20 or target > 1 or fraction > 1:
        raise ValueError("invalid core smoothing settings")
    return passes, target, fraction


def native_check(v, c, levels, f, m, improve_mm=0, *, core_smoothing=None, unlayered=False,
                 min_offset_mm=0.):
    operation = round(improve_mm * 1e6)
    if core_smoothing is not None:
        if improve_mm:
            raise ValueError("choose either column or fixed core smoothing")
        passes, target, fraction = _core_settings(core_smoothing)
        operation = -passes
    elif improve_mm < 0:
        raise ValueError("invalid layer depth")
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or c.ndim != 2
        or c.shape[1] != 8
        or f.ndim != 2
        or f.shape[1] != 4
        or levels.shape != (len(c),)
        or m.shape != (len(f),)
        or not np.isfinite(v).all()
        or not len(c)
        or not len(f)
        or min(c.min(), f.min(), levels.min()) < 0
        or max(c.max(), f.max()) >= len(v)
        or levels.max() > 128
        or not np.all(np.bincount(c.ravel(), minlength=len(v)))
        or not all(x.dtype.kind in "iu" for x in (c, levels, f, m))
    ):
        raise ValueError("Invalid Hex8/Quad4 data")
    with tempfile.TemporaryDirectory(prefix="hexcheck_") as tmp:
        wd = Path(tmp)
        compile_helper(wd, "check")
        with (wd / "check.bin").open("wb") as stream:
            np.array([len(v), len(c), len(f), operation], "<i4").tofile(stream)
            v.astype("<f8", copy=False).tofile(stream)
            for array in (c, levels, f, m):
                array.astype("<i4", copy=False).tofile(stream)
            np.array([int(unlayered)], "<i4").tofile(stream)
            if core_smoothing is not None:
                np.array([target, fraction], "<f8").tofile(stream)
            elif operation:
                np.array([min_offset_mm], "<f8").tofile(stream)
        run = subprocess.run([str(wd / "surface.exe")], cwd=wd, capture_output=True)
        if run.returncode:
            raise ValueError("Hex audit failed: " + run.stderr.decode(errors="replace"))
        if operation:
            moved = np.fromfile(wd / "moved.bin", dtype="<f8").reshape(v.shape)
            if core_smoothing is not None:
                locked = np.union1d(f, c[levels > 0])
                if not np.array_equal(moved[locked], v[locked]):
                    raise ValueError("core smoothing changed protected nodes")
            return moved
        return np.fromfile(wd / "quality.bin", dtype="<f8").reshape(len(c), 5)


def section_area(v, f, o, n):
    """Smallest closed section containing o, traced by edge IDs (generic plane)."""
    u = unit(np.cross(n, np.eye(3)[np.argmin(abs(n))]))
    basis = np.stack((u, np.cross(n, u)), axis=1)
    distance = (v - o) @ n
    # Avoid an exactly coplanar edge at a cut through a mesh vertex.
    distance[np.abs(distance) < 1.0e-10] = 1.0e-10
    above = distance[f] > 0
    cut = f[above.any(1) & ~above.all(1)]
    state = distance[cut] > 0
    i, j = np.nonzero(state != np.roll(state, -1, axis=1))
    a, b = cut[i, j], cut[i, (j + 1) % 3]
    if not len(a):
        raise ValueError("Specified cut misses surface")
    x = (v[a] + (v[b] - v[a]) * (distance[a] / (distance[a] - distance[b]))[:, None] - o) @ basis
    index = np.minimum(a, b).astype(np.int64) * len(v) + np.maximum(a, b)
    adj = {}
    for k, edge in enumerate(index):
        adj.setdefault(edge, []).append(k)
    areas = []
    while adj:
        start = cur = next(iter(adj))
        poly = []
        back = -1
        while cur in adj:
            options = adj.pop(cur)
            if len(options) != 2:
                raise ValueError("Open section contour")
            idx = options[0] if options[0] != back else options[1]
            back = idx ^ 1
            poly.append(x[idx])
            cur = index[idx ^ 1]
        if start != cur:
            raise ValueError("Inconsistent cut cycle")
        p = np.array(poly)
        q = np.roll(p, -1, axis=0)
        cross = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
        wind = np.arctan2(cross, (p * q).sum(1)).sum()
        if abs(wind) > np.pi:
            areas.append(abs(cross.sum()) * 0.5)
    if not areas:
        raise ValueError("No closed section containing cut origin")
    return min(areas)


def split_quads(quads):
    return np.vstack([quads[:, [0, 1, 2]], quads[:, [2, 3, 0]]])


def skin(v, f):
    ids, rev = np.unique(f, return_inverse=True)
    return v[ids], split_quads(rev.reshape(-1, 4)).astype(np.int64)


def geometry(v, f, m, reference, lines, caps, tears):
    import igl

    from .collision import check_intersections

    y, tri = skin(v, f)
    if len(igl.boundary_facets(tri)[0]) or not igl.is_edge_manifold(tri)[0]:
        raise ValueError("Open boundary or non-manifold edge")
    check_intersections(y, tri, "exterior")
    rv, rf = reference
    refvol = np.einsum("ij,ij->", normals(rv, rf), rv[rf[:, 0]]) / 6
    refchi = len(rv) - len(rf) // 2
    chi = len(y) - len(tri) // 2
    if refchi != chi:
        raise ValueError("Boundary genus differs from source")
    report = dict(surface_euler=chi, stl_volume_mm3=float(refvol), surface_self_intersections=0)
    report["ports"] = []
    for j, cap in enumerate(caps):
        attr = cap_tag(j)
        face = f[m == attr]
        if not len(face):
            raise ValueError(f"Missing P{j}")
        area = norm(normals(v, split_quads(face))).sum() / 2
        flatness = abs((v[np.unique(face)] - cap[:3]) @ cap[3:6]).max()
        report["ports"].append(
            dict(
                port=j,
                tag=attr,
                quad_count=len(face),
                area_mm2=float(area),
                max_plane_error_mm=float(flatness),
                area_error_pct=float(100 * (area / cap[6] - 1)),
            )
        )
    report["cuts"] = []
    for r in tears:
        o = np.array([float(r["cut_origin_" + a + "_mm"]) for a in "xyz"])
        n = unit(np.array([float(r["cut_n" + a]) for a in "xyz"]))
        a = section_area(rv, rf, o, n)
        d = section_area(y, tri, o, n)
        report["cuts"].append(
            dict(name=r["site"], stl_mm2=a, mesh_mm2=d, error_pct=(d / a - 1) * 100)
        )
    # Sample the complete traces with extra subdivisions between centerline records.
    rows = read_csv(lines)
    pts = np.array([[float(r[a + "_mm"]) for a in "xyz"] for r in rows])
    curves = np.array([r["curve"] for r in rows])
    ids = np.array([int(r["port_id"]) for r in rows])
    a = np.flatnonzero(curves[:-1] == curves[1:])
    q = np.vstack([pts[ids < 0]] + [pts[a] * w + pts[a + 1] * (1 - w) for w in (0.25, 0.5, 0.75)])
    winding = igl.fast_winding_number(y, tri, q)
    report["path_samples"] = len(q)
    report["outside"] = int(np.sum(winding < 0.5))
    if report["outside"]:
        raise ValueError("Centerline left the fluid domain")

    def distance_stats(A, B, S):
        tree = igl.AABB()
        tree.init(A, B)
        d = np.sqrt(tree.squared_distance(A, B, S)[0])
        return dict(
            sample_count=len(d),
            mean_mm=float(np.mean(d)),
            p95_mm=float(np.percentile(d, 95)),
            max_mm=float(d.max()),
            worst_mm=S[d.argmax()].tolist(),
        )

    report["source_vertices_to_mesh"] = distance_stats(y, tri, rv)
    report["mesh_vertices_and_centers_to_source"] = distance_stats(
        rv, rf.astype(np.int64), np.vstack([y, v[f].mean(1)])
    )
    return report


def summary(x):
    return dict(
        zip(
            ("min", "p01", "p05", "median", "p95", "p99", "max"),
            np.percentile(x, [0, 1, 5, 50, 95, 99, 100]).tolist(),
        )
    )


def metrics(v, c, levels, f, m, values):
    if not np.isfinite(values).all() or np.min(values) <= 0:
        raise ValueError("Nonpositive volume, scaled Jacobian or Bernstein lower bound")
    sj, vol, aspect, det, bound = values.T
    report = dict(
        points=len(v),
        hex8=len(c),
        quad4=len(f),
        connected_components=1,
        internal_faces=(6 * len(c) - len(f)) // 2,
        wall_quad_count=int(sum(m == WALL)),
        layer_count=int(levels.max()),
        layer_hex8=int(np.count_nonzero(levels)),
        core_hex8=int(sum(levels == 0)),
        unmatched_faces=0,
        nonpositive_bernstein=0,
        nonpositive_volume=0,
        volume_mm3=float(vol.sum()),
        min_volume_mm3=float(vol.min()),
        min_det_sample_mm3=float(det.min()),
        min_det_bernstein_mm3=float(bound.min()),
        corner_scaled_jacobian=summary(sj),
        edge_ratio=summary(aspect),
        below_020=int(np.sum(sj < 0.20)),
        below_030=int(np.sum(sj < 0.30)),
        worst_cell_zero_based=int(sj.argmin()),
        worst_center_mm=v[c[sj.argmin()]].mean(0).tolist(),
    )
    by_layer = []
    length = np.zeros(len(v))
    for k in range(int(levels.max()) + 1):
        selected = levels == k
        row = dict(
            layer=k,
            count=int(selected.sum()),
            sj=summary(sj[selected]),
            edge_ratio=summary(aspect[selected]),
        )
        if k:
            q = c[selected]
            if len(q) != report["wall_quad_count"]:
                raise ValueError("Inconsistent column count")
            outer, idx = np.unique(q[:, 4:], return_index=True)
            inner = q[:, :4].ravel()[idx]
            height = norm(v[inner] - v[outer])
            row["column_edges_mm"] = summary(height)
            length[inner] = length[outer] + height
        by_layer.append(row)
    report["layers"] = by_layer
    if report["layer_count"]:
        report["total_thickness_mm"] = summary(length[inner])
    return report


def _spacing(v, c, levels, f, m, cfg):
    from .wall_spacing import audit

    mask = levels > 0
    report, fields = audit(v, f[m == WALL], c[mask], cfg["layers"], cfg["first_mm"],
                           cfg["growth"], cfg.get("wall_spacing", {}), levels=levels[mask])
    data = {}
    for name, values in fields.items():
        array = np.full(len(m), -1, dtype=values.dtype)
        array[m == WALL] = values
        data[name] = [array]
    return report, data


def export(out, v, c, levels, f, m, a, caps, *, wall_data=None,
           extra_cell_data=None, extra_boundary_data=None):
    import meshio

    # Output coordinates in SI. Quality arrays with mm units are explicitly named.
    xyz = v * 0.001
    fields = {"fluid": [10, 3], "wall": [WALL, 2]}
    for j in range(len(caps)):
        fields["inlet_P0" if not j else "outlet_P" + str(j)] = [cap_tag(j), 2]
    labels = [m, np.full(len(c), 10, np.int32)]
    meshio.write(
        out / "fluid.msh",
        meshio.Mesh(
            xyz,
            [("quad", f), ("hexahedron", c)],
            field_data=fields,
            cell_data={"gmsh:physical": labels, "gmsh:geometrical": labels},
        ),
        file_format="gmsh22",
        binary=True,
    )
    data = {
        "LayerID": [levels],
        "ScaledJacobian": [a[:, 0].astype("f4")],
        "Volume_mm3": [a[:, 1].astype("f4")],
        "EdgeRatio": [a[:, 2].astype("f4")],
        "JacobianLowerBound_mm3": [a[:, 4].astype("f4")],
    }
    for key, values in (extra_cell_data or {}).items():
        if (key in data or not key or values.shape != (len(c),)
                or values.dtype.kind not in "iuf" or not np.isfinite(values).all()):
            raise ValueError("Invalid or duplicate extra Hex8 field " + str(key))
        data[key] = [values]
    meshio.write(
        out / "fluid.vtu", meshio.Mesh(xyz, [("hexahedron", c)], cell_data=data), binary=True
    )
    ids, rev = np.unique(f, return_inverse=True)
    surface = {"BoundaryID": [m]}
    for key, arrays in (wall_data or {}).items():
        if (key in surface or len(arrays) != 1 or arrays[0].shape != (len(f),)
                or arrays[0].dtype.kind not in "iuf" or not np.isfinite(arrays[0]).all()):
            raise ValueError("Invalid or duplicate wall spacing field " + str(key))
        surface[key] = arrays
    for key, values in (extra_boundary_data or {}).items():
        if (
            key in surface or not key or values.shape != (len(f),)
            or values.dtype.kind not in "iuf" or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid or duplicate extra Quad4 field " + str(key))
        surface[key] = [values]
    meshio.write(
        out / "boundaries.vtu",
        meshio.Mesh(
            xyz[ids],
            [("quad", rev.reshape(-1, 4))],
            cell_data=surface,
            point_data={"VolumePointID": ids},
        ),
        binary=True,
    )


def readback(out, *, wall_data=None):
    import meshio

    mesh = meshio.read(out / "fluid.msh", file_format="gmsh")
    vol = meshio.read(out / "fluid.vtu")
    bd = meshio.read(out / "boundaries.vtu")
    if (
        [block.type for block in mesh.cells] != ["quad", "hexahedron"]
        or [block.type for block in vol.cells] != ["hexahedron"]
        or [block.type for block in bd.cells] != ["quad"]
    ):
        raise ValueError("Only Hex8 volumes and Quad4 boundary faces are permitted")
    if wall_data is not None:
        for name, values in wall_data.items():
            if name not in bd.cell_data or not np.array_equal(values[0], bd.cell_data[name][0]):
                raise ValueError("wall spacing VTU mismatch")
    f, c = [block.data for block in mesh.cells]
    m, region = mesh.cell_data["gmsh:physical"]
    ids = bd.point_data["VolumePointID"]
    if (
        not np.array_equal(mesh.points, vol.points)
        or not np.array_equal(vol.cells[0].data, c)
        or not np.array_equal(bd.points, mesh.points[ids])
        or not np.array_equal(ids[bd.cells[0].data], f)
        or not np.array_equal(bd.cell_data["BoundaryID"][0], m)
        or (region != 10).any()
    ):
        raise ValueError("Gmsh and VTU data disagree")
    return mesh.points * 1000, c, vol.cell_data["LayerID"][0], f, m


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(out):
    from .bundle_io import _consistent, _read
    from .config import load_json, number

    out = Path(out)
    r = load_json(out / "quality.json")
    for name in ("fluid.msh", "fluid.vtu", "boundaries.vtu"):
        if sha(out / name) != r["sha256"][name]:
            raise ValueError("Checksum mismatch for " + name)
    v, c, levels, f, m = readback(out)
    swept = r.get("generator") == "sweep-hex"
    if swept:
        from .sweep_hex import generate

        expected = generate(r["settings"])
        if (not np.allclose(expected[0], v, rtol=0, atol=1.e-10)
                or any(not np.array_equal(a, b) for a, b in zip(expected[1:], (c, levels, f, m)))):
            raise ValueError("swept block differs from recipe")
    a = native_check(v, c, levels, f, m, unlayered=swept)
    test = metrics(v, c, levels, f, m, a)
    for key in ("hex8", "points", "quad4", "layer_hex8", "layer_count", "below_020"):
        if test[key] != r[key]:
            raise ValueError("Unexpected " + key)
    if not np.isclose(test["volume_mm3"], r["volume_mm3"], rtol=1.0e-10):
        raise ValueError("Volume mismatch")
    cfg = r.get("settings", {})
    if "core_smoothing" in cfg or "core_moved_nodes" in r:
        name = "core_before_mm.npy"
        if sha(out / name) != r["sha256"][name]:
            raise ValueError("core smoothing input checksum mismatch")
        before = np.load(out / name, allow_pickle=False)
        replay = native_check(before, c, levels, f, m, core_smoothing=cfg["core_smoothing"])
        test["core_moved_nodes"] = int(np.any(before != replay, axis=1).sum())
        if (test["core_moved_nodes"] != r["core_moved_nodes"]
                or not np.allclose(replay, v, atol=1.e-10, rtol=0)):
            raise ValueError("core smoothing replay mismatch")
    target = number(cfg.get("min_scaled_jacobian", 0.2), "min_scaled_jacobian")
    if a[:, 0].min() + 1e-12 < target:
        raise ValueError("Minimum scaled Jacobian below recipe target")
    for key in ("corner_scaled_jacobian", "edge_ratio"):
        for name, value in test[key].items():
            if not np.isclose(value, r[key][name], rtol=1e-9, atol=1e-12):
                raise ValueError("Hex8 distribution mismatch: " + key)
    fields = _read(out / "fluid.vtu").cell_data
    # The advanced quality bundle stores Verdict's minimum over the eight
    # corners and the centre, plus a separate field for the eight corners.
    scaled = a[:, 0]
    if "CornerScaledJacobian" in fields:
        from .hex_quality import center_scaled_jacobian

        if not np.allclose(fields["CornerScaledJacobian"][0], scaled, rtol=2e-6, atol=0):
            raise ValueError("Hex8 quality field mismatch: CornerScaledJacobian")
        scaled = scaled.copy()
        for start in range(0, len(c), 100000):
            section = slice(start, start + 100000)
            scaled[section] = np.minimum(scaled[section], center_scaled_jacobian(v, c[section]))
    for key, column in (("ScaledJacobian", 0), ("Volume_mm3", 1), ("EdgeRatio", 2),
                        ("JacobianLowerBound_mm3", 4)):
        expected = scaled if column == 0 else a[:, column]
        if key not in fields or not np.allclose(fields[key][0], expected, rtol=2e-6, atol=0):
            raise ValueError("Hex8 quality field mismatch: " + key)
    boundary = _read(out / "boundaries.vtu")
    if "wall_spacing" in r or "wall_spacing" in cfg or "SpacingPass" in boundary.cell_data:
        test["wall_spacing"], data = _spacing(v, c, levels, f, m, cfg)
        if (not _consistent(r.get("wall_spacing"), test["wall_spacing"])
                or any(name not in boundary.cell_data or
                       not np.array_equal(boundary.cell_data[name][0], values[0])
                       for name, values in data.items())):
            raise ValueError("wall spacing evidence mismatch")
    return test


def build(recipe, out):
    import json

    from .collision import check_intersections
    from .config import keys, load_json, number

    recipe = Path(recipe).resolve()
    cfg = load_json(recipe)
    keys(
        cfg,
        (
            "stl",
            "centerlines",
            "ports",
            "macro_size_mm",
            "link_size_mm",
            "first_mm",
            "layers",
            "growth",
        ),
        ("tears", "refit_mm", "min_scaled_jacobian", "wall_spacing", "core_smoothing",
         "min_offset_fraction"),
    )
    from .wall_spacing import settings as spacing_settings

    spacing_settings(cfg.get("wall_spacing", {}))
    if "core_smoothing" in cfg:
        _core_settings(cfg["core_smoothing"])
    src = {k: recipe.parent / cfg[k] for k in ("stl", "centerlines", "ports", "tears") if k in cfg}
    size, local, first, growth = [
        number(cfg[k], k) for k in ("macro_size_mm", "link_size_mm", "first_mm", "growth")
    ]
    count = cfg["layers"]
    if type(count) is not int or not 1 <= count <= 128 or growth < 1 or local > size:
        raise ValueError("Invalid layers, growth or link size")
    heights = first * growth ** np.arange(count, dtype=float)
    depth = float(heights.sum())
    if not 1.0e-5 < depth < 1000:
        raise ValueError("Layer stack outside supported range in mm")
    target = number(cfg.get("min_scaled_jacobian", 0.2), "min_scaled_jacobian")
    offset_floor = number(cfg.get("min_offset_fraction", 0), "min_offset_fraction", positive=False)
    if not 0 <= offset_floor <= 1:
        raise ValueError("min_offset_fraction must be in [0,1]")
    if target > 1:
        raise ValueError("min_scaled_jacobian cannot exceed 1")
    refit = number(cfg.get("refit_mm", 0.30), "refit_mm")
    out = Path(out)
    if out.exists():
        raise ValueError("Choose a new output directory")
    data, names, caps = inputs(src["centerlines"], src["ports"])
    tears = []
    if "tears" in src:
        by_name = {row["site"]: row for row in read_csv(src["tears"])}
        tears = list(by_name.values())
    v, f = load_stl(src["stl"])
    tag = label_caps(v, f, caps)
    print("Remeshing wall and planar caps...", flush=True)
    p, t, b = remesh(v, f, tag, data, names, caps, size, local, refit)
    check_intersections(p, t, "wall")
    core = p - layer_vectors(p, t, b, caps, depth)
    check_intersections(core, t, "offset")
    print("Building and optimizing the core...", flush=True)
    x, tet = fill(core, t, b, size)
    x = optimize(x, tet, p, t, b, min_offset_mm=depth*offset_floor)
    check_intersections(x[: len(p)], t, "optimized offset")
    y, c, levels, q, m = subdivide(x, tet, p, t, b, heights)
    print("Checking", len(c), "Hex8 and", len(q), "boundary quads...", flush=True)
    if not cfg.get("core_smoothing", {}).get("lock_as_generated", False):
        y = native_check(y, c, levels, q, m, depth, min_offset_mm=depth*offset_floor)
    if "core_smoothing" in cfg:
        original = y
        y = native_check(y, c, levels, q, m, core_smoothing=cfg["core_smoothing"])
    a = native_check(y, c, levels, q, m)
    r = metrics(y, c, levels, q, m, a)
    if a[:, 0].min() < target:
        raise ValueError(f"Minimum corner scaled Jacobian {a[:, 0].min():.6g} below {target}")
    # Use the exact SI round trip for reproducible extrema on symmetric walls.
    r["wall_spacing"], wall_data = _spacing(y * 0.001 * 1000, c, levels, q, m, cfg)
    r["geometry"] = geometry(y, q, m, (v, f), src["centerlines"], caps, tears)
    r["volume_error_pct"] = 100 * (r["volume_mm3"] / r["geometry"]["stl_volume_mm3"] - 1)
    r["settings"] = {k: w for k, w in cfg.items() if k not in src}
    r["source_sha256"] = {k: sha(w) for k, w in src.items()}
    r["coordinate_unit"] = "m"
    print("Writing Gmsh 2.2 and VTU...", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".hex-") as tmp:
        wd = Path(tmp) / "bundle"
        wd.mkdir()
        if "core_smoothing" in cfg:
            np.save(wd / "core_before_mm.npy", original, allow_pickle=False)
            r["core_moved_nodes"] = int(np.any(original != y, axis=1).sum())
        export(wd, y, c, levels, q, m, a, caps, wall_data=wall_data)
        rv, rc, rl, rf, rm = readback(wd, wall_data=wall_data)
        if not (
            np.allclose(rv, y, rtol=0, atol=1.0e-10)
            and all(np.array_equal(u, w) for u, w in [(rc, c), (rl, levels), (rf, q), (rm, m)])
        ):
            raise ValueError("Export changed mesh connectivity or attributes")
        r["sha256"] = {fn.name: sha(fn) for fn in wd.iterdir()}
        (wd / "quality.json").write_text(json.dumps(r, indent=2, allow_nan=False), encoding="utf8")
        wd.rename(out)
    return r
