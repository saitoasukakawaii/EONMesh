"""Tangential optimization of a Quad4 wall before sweeping a Hex8 volume."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .centerline_hex import norm


def project_one_ring(points, triangles, trial):
    """Closest point on each vertex's own incident triangles, in mm.

    Near a dissection flap a global nearest-point search can jump across
    the opposite surface. Only faces originally incident to a vertex are
    eligible. Each triangle contains its old point, so orthogonal projection
    onto that triangle cannot increase the displacement from that point.
    """
    x = np.asarray(points, dtype=float)
    q = np.asarray(triangles)
    y = np.asarray(trial, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or x.shape != y.shape
        or not len(x)
        or q.shape != (len(q), 3)
        or not len(q)
        or q.dtype.kind not in "iu"
        or q.min() < 0
        or q.max() >= len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid surface projection")
    best = norm(y - x) ** 2
    result = x.copy()

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    for k in range(0, len(q), 100000):
        group = q[k : k + 100000]
        a, b, c = x[group.T]
        u, v = b - a, c - a
        normal = np.cross(u, v)
        area2 = dot(normal, normal)
        if np.any(area2 <= 1.0e-30):
            raise ValueError("Degenerate wall triangle")
        for idx in group.T:
            t = y[idx]
            dv = t - a
            alpha = dot(np.cross(dv, v), normal) / area2
            beta = dot(np.cross(u, dv), normal) / area2
            p = a + alpha[:, None] * u + beta[:, None] * v
            dist = dot(p - t, p - t)
            dist[(alpha < 0.0) | (beta < 0.0) | (alpha + beta > 1.0)] = np.inf
            for start, end in ((a, b), (b, c), (c, a)):
                edge = end - start
                step = np.clip(dot(t - start, edge) / dot(edge, edge), 0.0, 1.0)
                candidate = start + step[:, None] * edge
                d2 = dot(candidate - t, candidate - t)
                take = d2 < dist
                p[take] = candidate[take]
                dist[take] = d2[take]
            active = dist < best[idx]
            np.minimum.at(best, idx, dist)
            active &= dist == best[idx]
            result[idx[active]] = p[active]
    return result


def redistribute(
    points,
    quads,
    project,
    *,
    weights=None,
    target_mm=0.5,
    cycles=20,
    steps=8,
    strength=0.8,
    threshold=0.5,
    callback=None,
):
    """Optimize wall normals and local sizes, then project to the reference.

    The projector maps a group of trial points to reference points in mm.
    Zero weights fix rims or designated features exactly. A fixed wall in an
    existing layered mesh should not be moved by this pre-sweep operation.
    """
    x = np.asarray(points, dtype=np.float64, order="C").copy()
    faces = np.asarray(quads)
    n, m = len(x), len(faces)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype="f8")
    if (
        x.shape != (n, 3)
        or faces.shape != (m, 4)
        or not n
        or not m
        or w.shape != (n,)
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= n
        or max(m, n) >= 2**31
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
        or w.min() < 0.0
        or w.max() > 1.0
        or not callable(project)
        or not np.isfinite([target_mm, strength, threshold]).all()
        or target_mm <= 0.0
        or strength < 0.0
        or not 0.0 < threshold <= 1.0
        or type(cycles) is not int
        or not 1 <= cycles <= 1000
        or type(steps) is not int
        or not 1 <= steps <= 100
    ):
        raise ValueError("Invalid Quad4 redistribution inputs")
    faces = faces.astype("<i4", copy=False)
    active = w > 0.0
    momentum = np.zeros_like(x)
    if not np.any(active):
        return x
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if not compiler:
        raise ValueError("Provide a C++17 compiler via CXX or install g++")
    with tempfile.TemporaryDirectory(prefix="quad4_") as tmp:
        wd = Path(tmp)
        exe = wd / "quad4.exe"
        subprocess.run(
            [
                compiler,
                "-O3",
                "-std=c++17",
                "-fno-math-errno",
                str(Path(__file__).with_name("hex_wall_opt.cpp").resolve()),
                "-o",
                str(exe),
            ],
            cwd=wd,
            check=True,
        )

        def run(ref, y, vel, count):
            with (wd / "quad.bin").open("wb") as f:
                np.array([n, m, count], "<i4").tofile(f)
                np.array([target_mm, strength, threshold], "<f8").tofile(f)
                for a in (ref, faces, y, vel, w):
                    a.tofile(f)
            subprocess.run([str(exe)], check=True, cwd=wd)
            data = np.fromfile(wd / "quadpoints.bin", "<f8").reshape(2, n, 3)
            if not np.isfinite(data).all() or not np.array_equal(ref[~active], data[0, ~active]):
                raise ValueError("Quad4 optimizer produced an invalid step")
            return data

        for i in range(cycles):
            y, momentum = run(x, x, momentum, steps)
            trial = y[active]
            mapped = np.asarray(project(trial.copy()))
            if mapped.shape != trial.shape or not np.isfinite(mapped).all():
                raise ValueError("Invalid projection to reference surface")
            # Avoid a projection error moving an entire patch across a fold.
            gap = norm(mapped - trial)
            trial += (mapped - trial) * np.minimum(
                w[active], 0.15 * target_mm / np.maximum(gap, 1.0e-14)
            )[:, None]
            y[active] = trial
            x, momentum = run(x, y, momentum, 0)
            if callback is not None:
                callback(i + 1, x.copy())
    return x
