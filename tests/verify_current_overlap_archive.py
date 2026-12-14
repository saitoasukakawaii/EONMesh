"""MESH-59C3/59B: complete pinned fluid current-geometry audit, no solver rerun."""
import argparse
import hashlib
import importlib.util
import io
import itertools
import json
import platform
import resource
import time
import zipfile
from pathlib import Path

import numpy as np
import scipy

from eonmesh import conservative_remap as remap
from eonmesh import exact_overlap as exact
from eonmesh import p1_projection as p1

ARCHIVE_SHA = "b568d609d60839b56309a8107aa0558fc15fdab6ae74f2e043996f82497aad94"
BASELINE_COMMIT = "209c91b4184e19dd1d495ee085681a213f968e23"
BASELINE_BLOB = "956d30bac226f01dd892428dec2426689fe4773a"
SNAPSHOTS = {
    "source-neutral": "193383103a5fccaf9e488321f1c3c52b53f8e87632abfc081bfbf0520974ccf8",
    "reference": "b6f9402aa4e034979550451301ac174c79b1f8474c93c23f65e7741272a53a2e",
}
EXPECTED = {"physical": (9892, 1959), "previous_physical": (9912, 1952)}
TOL = 2e-9


def load_baseline(path):
    raw = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != BASELINE_BLOB:
        raise ValueError("baseline exact overlap Git blob differs")
    spec = importlib.util.spec_from_file_location("mesh59c1_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_snapshot(archive, kind):
    def name(rank):
        return f"nonnested/target-{rank}/pipeline/{kind}/reference-state.npz"
    raw = archive.read(name(1))
    if hashlib.sha256(raw).hexdigest() != SNAPSHOTS[kind]:
        raise ValueError("pinned state snapshot differs")
    if archive.read(name(2)) != raw:
        raise ValueError("rank variants no longer share identical snapshots")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def peak(a):
    return float(np.max(np.abs(a)))


def fluid(state, key):
    t = state["cells"][state["regions"] == 10]
    ids = np.unique(t)
    t = np.searchsorted(ids, t)
    X = state["points"][ids]
    u = state[key][ids, :3]
    x = X + state[key][ids, 4:7]
    faces = np.sort(t[:, list(itertools.combinations(range(4), 3))].reshape(-1, 3), axis=1)
    faces, count = np.unique(faces, return_counts=True, axis=0)
    if np.any(count > 2):
        raise ValueError("nonmanifold fluid mesh")
    trace = np.unique(faces[count == 1])
    V = np.linalg.det(x[t[:, 1:]] - x[t[:, :1]])/6
    if (len(t), len(x), len(trace)) != (216, 68, 50) or not np.isfinite(V).all() or np.any(V <= 0):
        raise ValueError("archived fluid geometry differs")
    return X, x, u, t, trace, V


def coverage(i, j, weight, av, bv):
    return [peak(np.bincount(i, weights=weight, minlength=len(av))/av-1),
            peak(np.bincount(j, weights=weight, minlength=len(bv))/bv-1)]


def projection_check(x, y, t, s, u, old_target, fixed, g, av, bv, i, j, w, C, count):
    """Use production application/solve and an independently assembled dense KKT."""
    r, q = np.full(len(t), 10, dtype=np.int64), np.full(len(s), 10, dtype=np.int64)
    remapping = remap.OverlapMap(i, j, w, av, bv, r, q, TOL, count)
    source_cell = u[t].mean(axis=1)
    p0, report0 = remapping.apply(source_cell)
    src, dst = np.zeros((len(t), 4)), np.zeros((len(s), 4))
    np.add.at(src, i, C.sum(axis=1))
    np.add.at(dst, j, C.sum(axis=2))
    projection = p1.ProjectionMap(i, j, C, src, dst, TOL, count)
    v, lam, report1 = p1.project(x, t, r, y, s, q, u, fixed_nodes=fixed,
                                 fixed_values=g, overlap=projection, tolerance=TOL)
    # Independent consistent mass, cross RHS and mean equality, without
    # using the production sparse assembly or Schur-complement solve.
    n = len(y)
    M = np.zeros((n, n))
    rhs = np.zeros_like(y)
    for c, volume in zip(s, bv):
        M[np.ix_(c, c)] += volume*(np.ones((4, 4))+np.eye(4))/20
    for a, b, block in zip(i, j, C):
        np.add.at(rhs, s[b], block@u[t[a]])
    lump = M.sum(axis=1)
    total = float(bv.sum())
    required = av@source_cell
    scale = av@np.abs(u[t]).mean(axis=1)
    M /= total
    rhs /= total
    D = lump/total
    free = np.setdiff1d(np.arange(n), fixed)
    K = np.block([[M[np.ix_(free, free)], D[free, None]],
                  [D[None, free], np.zeros((1, 1))]])
    R = np.vstack((rhs[free]-M[np.ix_(free, fixed)]@g,
                   required[None, :]/total-D[fixed][None, :]@g))
    oracle = np.linalg.solve(K, R)
    np.testing.assert_array_equal(v[fixed], g)
    np.testing.assert_allclose(v[free], oracle[:-1], rtol=2e-9,
                               atol=2e-12*peak(u))
    residual = M@v-rhs+D[:, None]*oracle[-1]
    denom = np.max(np.abs(M@v)+np.abs(rhs)+np.abs(D[:, None]*oracle[-1]), axis=0)
    stationarity = peak(np.max(np.abs(residual[free]), axis=0)/np.maximum(denom, np.finfo(float).tiny))
    signed_error = [peak(np.abs(integral-required)/np.maximum(scale, np.finfo(float).tiny))
                    for integral in (bv@p0, lump@v)]
    if max(signed_error) > TOL+1e-12 or stationarity > 5e-10:
        raise ValueError("independent projected momentum or stationarity audit failed")
    return dict(p0=report0, p1=report1, signed_momentum_relative_error=signed_error,
                fixed_trace_nodes=len(fixed), free_nodes=len(free),
                fixed_trace_max_abs_error=peak(v[fixed]-g),
                independent_kkt_max_abs_difference=peak(v[free]-oracle[:-1]),
                independent_stationarity_relative_error=stationarity,
                archived_reference_velocity_max_abs_difference=peak(v-old_target))


def audit_level(a, b, key, baseline):
    X, x, u, t, trace, av = fluid(a, key)
    Y, y, target_u, s, fixed, bv = fluid(b, key)
    lookup = {tuple(X[i]): int(i) for i in trace}
    mapped = np.array([lookup[tuple(Y[j])] for j in fixed])
    if len(np.unique(mapped)) != len(trace):
        raise ValueError("nonbijective fixed trace")
    np.testing.assert_array_equal(x[mapped], y[fixed])
    np.testing.assert_array_equal(u[mapped], target_u[fixed])
    g = u[mapped]
    A, B = x[t], y[s]
    lo, hi, lo2, hi2 = A.min(axis=1), A.max(axis=1), B.min(axis=1), B.max(axis=1)
    # Independent exhaustive AABB enumeration, only one target row at
    # a time. This is a bounded pinned 216x216 diagnostic, not MPI search.
    pairs = [(int(i), j) for j in range(len(B))
             for i in np.flatnonzero(np.all(np.minimum(hi, hi2[j]) >
                                           np.maximum(lo, lo2[j]), axis=1))]
    count, positive = EXPECTED[key]
    if len(pairs) != count:
        raise ValueError("archived candidate count differs")
    args = []
    for i, j in pairs:
        o = np.minimum(lo[i], lo2[j])
        scale = float((np.maximum(hi[i], hi2[j])-o).max())
        args.append((A[i], B[j], o, scale))
    exact._prepare_tet.cache_clear()
    start = time.perf_counter()
    new = [exact.intersection(*arg) for arg in args]
    new_seconds = time.perf_counter()-start
    cache = exact._prepare_tet.cache_info()._asdict()
    start = time.perf_counter()
    old = [baseline.intersection(*arg) for arg in args]
    old_seconds = time.perf_counter()-start
    for left, right in zip(old, new):
        if (left is None) != (right is None):
            raise ValueError("exact overlap classification changed")
        if left is not None:
            for v, w in zip(left, right):
                np.testing.assert_array_equal(v, w)
    ev = np.array([0. if item is None else item[-1] for item in new])
    del old, new
    if np.count_nonzero(ev) != positive:
        raise ValueError("archived positive overlap count differs")
    start = time.perf_counter()
    p0 = np.array([remap.intersection_volume(v, w) for v, w, _, _ in args])
    p0_seconds = time.perf_counter()-start
    start = time.perf_counter()
    C = np.array([p1.cross_mass(v, w) for v, w, _, _ in args])
    p1_seconds = time.perf_counter()-start
    p1v = C.sum(axis=(1, 2))
    active = ev > 0
    for result in (p0, p1v):
        np.testing.assert_array_equal(result > 0, active)
        np.testing.assert_allclose(result, ev, rtol=TOL, atol=0)
    np.testing.assert_allclose(p1v, p0, rtol=2e-10, atol=0)
    i, j = np.asarray(pairs, dtype=np.int64).T
    cov = {k: coverage(i, j, value, av, bv)
           for k, value in (("exact", ev), ("p0", p0), ("p1", p1v))}
    src, dst = np.zeros((len(A), 4)), np.zeros((len(B), 4))
    np.add.at(src, i, C.sum(axis=1))
    np.add.at(dst, j, C.sum(axis=2))
    moment = [peak(4*src/av[:, None]-1), peak(4*dst/bv[:, None]-1)]
    if max(*moment, *(v for pair in cov.values() for v in pair)) > TOL:
        raise ValueError("current fluid coverage or first moment failed")
    fields = projection_check(x, y, t, s, u, target_u, fixed, g, av, bv,
                              i[active], j[active], p0[active], C[active], count)
    return dict(candidate_pairs=count, positive_pairs=positive, exact_outputs_identical=True,
                source_cells=len(A), target_cells=len(B),
                exact_baseline_seconds=old_seconds, exact_cached_cold_seconds=new_seconds,
                p0_seconds=p0_seconds, p1_seconds=p1_seconds, cache=cache,
                source_target_relative_volume_coverage=cov,
                source_target_relative_first_moment=moment,
                max_p0_pair_relative_error=peak(p0[active]/ev[active]-1),
                max_p1_pair_relative_error=peak(p1v[active]/ev[active]-1),
                fields=fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("pinned source archive differs")
    baseline = load_baseline(args.baseline)
    with zipfile.ZipFile(args.archive) as archive:
        a, b = (load_snapshot(archive, k) for k in ("source-neutral", "reference"))
    levels = {}
    for key in EXPECTED:
        levels[key] = audit_level(a, b, key, baseline)
        print(json.dumps({key: levels[key]}, allow_nan=False), flush=True)
    report = dict(format=1, source_run=49212239065, artifact_id=16716964797,
                  archive_sha256=ARCHIVE_SHA, baseline_commit=BASELINE_COMMIT,
                  baseline_blob=BASELINE_BLOB, snapshots=SNAPSHOTS, tolerance=TOL,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  levels=levels, fluid_current_overlap_verified=True,
                  fixed_trace_momentum_projection_verified=True,
                  physical_case_rerun=False, strict_current_continuation_verified=False,
                  scope="archived fluid endpoint and previous geometry only; no solid transfer, stabilized pressure constraint or physical continuation")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
