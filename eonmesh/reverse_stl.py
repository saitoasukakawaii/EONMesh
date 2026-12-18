"""Tessellate the fitted surfaces with identical interface samples and planar ports."""

import igl
import igl.triangle as triangle
import meshio
import numpy as np
from igl.copyleft import cgal

from .reverse_cage import as_tri, gridquads, norm, unit
from .reverse_fit import sample
from .surface_prep import _orient, _read


def _surface(file, centers):
    with np.load(file, allow_pickle=False) as data:
        v, g = sample(data["ctrl"], data["grid"], 8)
    q = gridquads(g).reshape(-1, 4)
    flip = norm(v[q[:, 1]] - v[q[:, 3]]) < norm(v[q[:, 0]] - v[q[:, 2]])
    q[flip] = np.roll(q[flip], -1, axis=1)
    t = as_tri(q)
    rings = {}
    for loop in igl.boundary_loop_all(t):
        j = int(np.argmin(norm(centers - v[loop].mean(0))))
        if j in rings:
            raise ValueError("ambiguous sampled port")
        rings[j] = np.array(loop)
    if len(rings) != len(centers):
        raise ValueError("lost sampled port")
    return v, t, rings


def _cap(p, inner, outer, port):
    c, w = port.center, port.normal
    axis = np.eye(3)[np.argmin(abs(w))]
    u = unit(np.cross(w, axis))
    axes = np.array([u, np.cross(w, u)])
    ids = np.concatenate([inner, outer]) if outer is not None else inner
    xy = (p[ids] - c) @ axes.T
    k = np.arange(len(inner))
    e = np.c_[k, np.roll(k, -1)]
    holes = np.zeros((0, 2))
    if outer is not None:
        v = np.arange(len(outer)) + len(inner)
        e = np.vstack([e, np.c_[v, np.roll(v, -1)]])
        holes = xy[k].mean(0)[None]
    area = float(np.median(norm(xy[e[:, 0]] - xy[e[:, 1]])) ** 2)
    pts, f, *_ = triangle.triangulate(xy, e, holes, flags=f"pq25Ya{area:.12f}Q")
    if not len(f) or not np.array_equal(pts[: len(ids)], xy):
        raise ValueError("invalid triangulated port")
    labels = np.r_[ids, np.arange(len(p), len(p) + len(pts) - len(ids))]
    out = np.vstack([p, c + pts[len(ids) :] @ axes])
    return out, labels[f]


def _write(path, p, t):
    meshio.write_points_cells(path, p, [("triangle", t)], file_format="stl", binary=True)
    v, w, _ = _read(path, None)
    before = w.copy()
    if _orient(w, len(v)) or not np.array_equal(before, w):
        raise ValueError("exported STL has an opening or a reversed triangle")
    if len(cgal.remesh_self_intersections(v, w, detect_only=True, first_only=True)[2]):
        raise ValueError("exported STL intersects itself")
    x = v[w]
    E = norm(x - np.roll(x, 1, axis=1))
    Q = 2 * np.sqrt(3) * norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])) / (E**2).sum(1)
    vol = np.linalg.det(x - v.mean(0)).sum() / 6
    if vol <= 0 or Q.min() <= 0:
        raise ValueError("invalid volume or degenerate triangle in repaired STL")
    return dict(
        vertices=len(v),
        triangles=len(t),
        volume_mm3=float(vol),
        min_triangle_quality=float(Q.min()),
    )


def repaired_stl(folder, ports):
    centers = np.asarray([p.center for p in ports])
    i, si, ir = _surface(folder / "wall3.npz", centers)
    o, so, orr = _surface(folder / "wall14.npz", centers)
    p = np.vstack([i, o])
    tf = [si[:, ::-1]]
    ts = [si, so + len(i)]
    for j, port in enumerate(ports):
        p, cap = _cap(p, ir[j], None, port)
        p, ann = _cap(p, ir[j], orr[j] + len(i), port)
        tf.append(cap)
        ts.append(ann)
    out = folder / "export"
    return dict(
        fluid=_write(out / "fluid.stl", p, np.vstack(tf)),
        wall=_write(out / "wall.stl", p, np.vstack(ts)),
    )
