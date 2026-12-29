"""Variational Q1 Hex8 optimization. Coordinates and target Jacobians use mm.

All energies use 2x2x2 Gauss quadrature and a positive determinant bound on
the complete trilinear element. The target W is fixed during each solve.
"""

from __future__ import annotations

import atexit
import ctypes as ct
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from threading import Lock

import numpy as np

METHODS = ("tmop", "hyperelastic", "winslow")
EDGES = np.array(
    [[0, 1], [3, 2], [4, 5], [7, 6], [0, 3], [1, 2], [4, 7], [5, 6], [0, 4], [1, 5], [2, 6], [3, 7]]
)
_library = {}
_lock = Lock()


def _load(parallel):
    """Compile only the requested variant in a private process-local directory."""
    with _lock:
        if parallel in _library:
            return _library[parallel]
        cxx = shutil.which(os.environ.get("CXX", "g++"))
        if not cxx:
            raise ValueError("A C++17 compiler is required for Hex8 energies")
        tmp = tempfile.TemporaryDirectory(prefix="eon_q1_")
        try:
            dll = Path(tmp.name) / ("energy.dll" if os.name == "nt" else "energy.so")
            command = [cxx, "-O3", "-std=c++17", "-shared", "-fno-math-errno"]
            if os.name != "nt":
                command.append("-fPIC")
            else:
                command.extend(["-static-libgcc", "-static-libstdc++"])
            if parallel:
                command.append("-fopenmp")
            command.extend([str(Path(__file__).with_suffix(".cpp").resolve()), "-o", str(dll)])
            run = subprocess.run(command, cwd=tmp.name, capture_output=True)
            if run.returncode:
                raise RuntimeError(run.stderr.decode(errors="replace")[-2400:])
            if os.name == "nt":
                with os.add_dll_directory(str(Path(cxx).resolve().parent)):
                    lib = ct.CDLL(str(dll))
            else:
                lib = ct.CDLL(str(dll))
        except BaseException:
            tmp.cleanup()
            raise
        i, r = ct.c_int, ct.c_double
        fp = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
        ix = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
        lib.q1_audit.argtypes = [i, fp, ix, i, fp]
        lib.q1_audit.restype = None
        lib.q1_energy.argtypes = [i, i, i, r, fp, ix, fp, i, fp, fp, fp, fp]
        lib.q1_energy.restype = i
        lib.q1_aggregate.argtypes = [i, ix, ix, fp, ix]
        lib.q1_aggregate.restype = i

        def release():
            if os.name == "nt":
                import _ctypes

                _ctypes.FreeLibrary(lib._handle)
            tmp.cleanup()

        atexit.register(release)
        _library[parallel] = lib
        return lib


def arrays(points, cells, threads=1):
    v = np.require(points, dtype=np.float64, requirements=["C", "A"])
    c = np.asarray(cells)
    if (
        type(threads) is not int
        or not 1 <= threads <= 256
        or v.ndim != 2
        or v.shape[1] != 3
        or not 0 < len(v) < 2**31
        or c.ndim != 2
        or c.shape[1] != 8
        or not 0 < len(c) < 2**31
        or c.dtype.kind not in "iu"
        or c.min() < 0
        or c.max() >= len(v)
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid Q1 points, connectivity or thread count")
    return v, np.require(c, dtype=np.int32, requirements=["C", "A"])


def _audit(v, c, threads):
    out = np.empty((len(c), 5))
    _load(threads > 1).q1_audit(len(c), v, c, threads, out)
    if not np.isfinite(out).all():
        raise ValueError("Invalid Q1 measurements")
    return out


def audit(points, cells, threads=1):
    """Corner SJ, volume, edge ratio, sampled determinant and Bernstein bound."""
    v, c = arrays(points, cells, threads)
    return _audit(v, c, threads)


def _targets(target, n, volumes):
    if target is None:
        if np.any(volumes <= 0.0):
            raise ValueError("Positive target volumes required")
        data = np.zeros((n, 10))
        data[:, [0, 4, 8]] = 1.0 / np.cbrt(volumes[:, None])
        data[:, 9] = volumes
        return data
    w = np.asarray(target, float)
    if w.shape == (3, 3):
        w = w[None]
    if w.shape not in ((1, 3, 3), (n, 3, 3)) or not np.isfinite(w).all():
        raise ValueError("Target must be a finite 3x3 matrix or one per Hex8")
    out = np.empty((len(w), 10))
    for a in range(0, len(w), 65536):
        sl = slice(a, a + 65536)
        m = w[sl]
        d = np.linalg.det(m)
        if not np.isfinite(d).all() or np.any(d <= 1e-12 * np.max(abs(m), axis=(1, 2)) ** 3):
            raise ValueError("Singular, ill-conditioned or reversed target")
        out[sl, :9] = np.linalg.inv(m).reshape(-1, 9)
        out[sl, 9] = d
    if not np.isfinite(out).all():
        raise ValueError("Non-finite inverse target")
    return out


def _law(method, weight):
    if method not in METHODS:
        raise ValueError("Expected tmop, hyperelastic or winslow")
    kind = METHODS.index(method)
    scale = (0.5, 1.5, 1.0)[kind] if weight is None else weight
    if not np.isscalar(scale) or not np.isfinite(scale) or scale < 0.0:
        raise ValueError("Nonnegative material/metric coefficient required")
    return kind, float(scale)


def _evaluate(v, c, targets, law, floor, threads):
    e, b = np.empty(len(c)), np.empty(len(c))
    g = np.zeros_like(v)
    rc = _load(threads > 1).q1_energy(
        len(c), threads, *law, v, c, targets, 0 if len(targets) == 1 else 10, floor, e, g, b
    )
    if rc < 0:
        raise RuntimeError("Could not allocate integration buffer")
    if rc or not np.isfinite(g).all():
        return None
    return float(e.sum()), g, b


def energy(points, cells, target, *, method="tmop", weight=None, threads=1):
    """Return integrated energy and analytic gradient for a fixed W.

    weight is the 316 coefficient, lambda/mu or Winslow regularization,
    respectively. Use a fixed target for finite differences.
    """
    v, c = arrays(points, cells, threads)
    if target is None:
        raise ValueError("Provide an explicit target for energy evaluation")
    result = _evaluate(
        v, c, _targets(target, len(c), None), _law(method, weight), np.zeros(len(c)), threads
    )
    if result is None:
        raise ValueError("Nonpositive Bernstein bound or non-finite energy")
    return result[:2]


def _inner(a, b):
    return float(np.einsum("ij,ij->", a, b))


def _direction(g, pairs, precondition):
    q = g.copy()
    alpha = []
    for s, y, r in reversed(pairs):
        t = r * _inner(s, q)
        q -= t * y
        alpha.append(t)
    d = precondition(q)
    if pairs:
        s, y, r = pairs[-1]
        d *= np.clip(1.0 / (r * _inner(y, precondition(y))), 1.0e-5, 1.0e5)
    for (s, y, r), a in zip(pairs, reversed(alpha)):
        d += s * (a - r * _inner(y, d))
    return -d


def optimize(
    points,
    cells,
    free,
    *,
    method="tmop",
    target=None,
    weight=None,
    iterations=25,
    levels=1,
    threads=1,
    memory=5,
    min_relative=0.2,
    trust=0.32,
    tolerance=1.0e-7,
):
    """Move a boolean subset of nodes with all incident elements included.

    By default each matrix is a cube of the original integrated element
    volume. Set target to a positive (3,3) or (n,3,3) target Jacobian W.
    levels > 1 enables a multigrid V-cycle inside each quasi-Newton step.
    memory=0 uses the preconditioned steepest descent direction.
    """
    v, c = arrays(points, cells, threads)
    free = np.asarray(free)
    law = _law(method, weight)
    if (
        free.shape != (len(v),)
        or free.dtype.kind != "b"
        or type(iterations) is not int
        or not 0 <= iterations <= 10000
        or type(memory) is not int
        or not 0 <= memory <= 32
        or type(levels) is not int
        or not 1 <= levels <= 16
        or not 0 < min_relative < 1.0
        or not 0 < trust <= 1.0
        or not 0 < tolerance < 1.0
    ):
        raise ValueError("Invalid free-node mask or optimization controls")
    from .hex_multigrid import Hierarchy, metric_graph

    initial = _audit(v, c, threads)
    if initial.min() <= 0.0:
        raise ValueError("Require positive Bernstein bounds on the input")
    info = dict(
        method=method,
        weight=law[1],
        free_nodes=int(free.sum()),
        iterations=0,
        minimum_before=float(initial[:, 4].min()),
        line_search_rejections=0,
        minimum_after=float(initial[:, 4].min()),
        multigrid_levels=[],
        v_cycles=0,
        status="fixed",
        history=[],
    )
    if target is not None:
        target = np.asarray(target, dtype=float)
        if target.shape not in ((3, 3), (1, 3, 3), (len(c), 3, 3)):
            raise ValueError("Incompatible target shape")
        # Validate even fixed cells, so a malformed target cannot be silently ignored.
        if target.ndim == 3 and len(target) > 1:
            for k in range(0, len(target), 65536):
                _targets(target[k : k + 65536], len(target[k : k + 65536]), None)
        else:
            _targets(target, len(c), None)
    if not free.any():
        return v.copy(), info
    if not np.all(np.bincount(c.ravel(), minlength=len(v))[free]):
        raise ValueError("Missing cell for selected free node")
    # Only evaluate elements incident to an active DOF. Include the full halo.
    use = free[c].any(axis=1)
    ids = np.unique(c[use])
    ix = np.full(len(v), -1, "i4")
    ix[ids] = np.arange(len(ids))
    sub = ix[c[use]]
    mask = free[ids]
    x = v[ids]
    if target is not None and target.ndim == 3 and len(target) > 1:
        target = target[use]
    packed = _targets(target, len(sub), initial[use, 1])
    floor = initial[use, 4] * min_relative
    pinned_min = float(initial[~use, 4].min(initial=np.inf))
    info["active_hex8"] = int(len(sub))
    graph = metric_graph(sub, packed, mask, diagonal=levels == 1)
    mg = None
    if levels == 1:

        def precondition(q):
            return q / graph[:, None]
    else:
        mg = Hierarchy(
            graph, levels, coarse_size=min(48, max(1, len(graph.data) // 100)), parallel=threads > 1
        )
        precondition = mg.apply
        info["multigrid_levels"] = mg.shapes
    result = _evaluate(x, sub, packed, law, floor, threads)
    if result is None:
        raise ValueError("Non-finite initial energy")
    f, g, bound = result
    g = g[mask]
    initial_g = np.sqrt(_inner(g, g))
    scale = np.full(len(x), np.inf)
    for a, b in EDGES:
        delta = x[sub[:, a]] - x[sub[:, b]]
        h = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        np.minimum.at(scale, sub[:, a], h)
        np.minimum.at(scale, sub[:, b], h)
    limit = trust * scale[mask]
    info.update(energy_before=f, history=[f], status="iteration_limit")
    pairs = []
    for k in range(iterations):
        if np.sqrt(_inner(g, g)) <= max(tolerance * initial_g, 1.0e-12 * np.sqrt(np.sum(limit**4))):
            info["status"] = "converged"
            break
        d = _direction(g, pairs, precondition)
        slope = _inner(d, g)
        if not np.isfinite(slope) or slope >= 0.0:
            pairs.clear()
            d = -precondition(g)
            slope = _inner(d, g)
            if not np.isfinite(slope) or slope >= 0.0:
                raise ValueError("Non-descent direction")
        ratio = np.max(np.linalg.norm(d, axis=1) / limit)
        step = 1.0 / max(1.0, ratio)
        trial = x.copy()
        for _ in range(24):
            trial[mask] = x[mask] + step * d
            answer = _evaluate(trial, sub, packed, law, floor, threads)
            if answer is not None and answer[0] < f and answer[0] <= f + 1.0e-4 * step * slope:
                break
            step *= 0.5
            info["line_search_rejections"] += 1
        else:
            info["status"] = "stalled"
            break
        value, new_gradient, bound = answer
        new_gradient = new_gradient[mask]
        if memory:
            s = step * d
            y = new_gradient - g
            sy = _inner(s, y)
            if sy > 1.0e-10 * np.sqrt(_inner(s, s) * _inner(y, y)):
                pairs.append((s, y, 1.0 / sy))
                if len(pairs) > memory:
                    pairs.pop(0)
        x, g, f = trial, new_gradient, value
        info["history"].append(f)
        info["iterations"] = k + 1
    out = v.copy()
    out[ids] = x
    info.update(
        energy_after=f,
        minimum_after=min(pinned_min, float(bound.min())),
        moved_nodes=int(np.count_nonzero(np.any(v != out, axis=1))),
    )
    if mg is not None:
        info.update(v_cycles=mg.cycles, coarse_correction_norm=mg.coarse_correction_norm)
    return out, info
