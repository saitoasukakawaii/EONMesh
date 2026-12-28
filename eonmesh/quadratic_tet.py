"""Conforming Tet10 geometry with shared, bounded midside correction."""

from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from .bundle_io import _hash, _read, _write_json
from .quality import analyze
from .schema import number
from .tet10_quality import EDGE_ORDER
from .tet10_subdivision import audit_recursive


def elevate(points, cells, regions, *, edges=None, targets=None, max_relaxation=0.0):
    """Apply prescribed edge coordinates once. Never relax exterior or interface edges."""
    p, t, r = map(np.asarray, (points, cells, regions))
    a = analyze(p, t, r)
    p = p.astype(float, copy=False)
    budget = number(max_relaxation, "max_relaxation", positive=False)
    if budget < 0 or (edges is None) != (targets is None):
        raise ValueError("invalid edge prescription or relaxation")
    pairs = np.sort(t[:, EDGE_ORDER].reshape(-1, 2), axis=1)
    unique, idx = np.unique(pairs, axis=0, return_inverse=True)
    idx = idx.reshape(-1, 6)
    ten = np.column_stack((t, idx + len(p))).astype(np.int64)
    mids = p[unique].mean(axis=1)
    requested = mids.copy()
    if edges is not None:
        e, y = map(np.asarray, (edges, targets))
        if (
            e.ndim != 2
            or e.shape[1] != 2
            or not len(e)
            or e.dtype.kind not in "iu"
            or e.min() < 0
            or e.max() >= len(p)
            or y.shape != (len(e), 3)
            or y.dtype.kind not in "iuf"
            or not np.isfinite(y).all()
        ):
            raise ValueError("invalid midside targets")
        lookup = {tuple(pair): i for i, pair in enumerate(unique.tolist())}
        ids = np.array([lookup.get(tuple(pair), -1) for pair in np.sort(e, axis=1).tolist()])
        if np.any(ids < 0) or len(np.unique(ids)) != len(ids):
            raise ValueError("unknown or duplicate target edge")
        requested[ids] = y
    # Determine protected edge IDs from the oriented boundary and material faces.
    protected = np.sort(a.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    key = unique[:, 0].astype(np.int64) * len(p) + unique[:, 1].astype(np.int64)
    lock = np.zeros(len(unique), dtype=bool)
    lock[np.searchsorted(key, protected[:, 0].astype(np.int64) * len(p) + protected[:, 1])] = True
    x = np.vstack((p, requested))
    orig = audit_recursive(x, ten)
    check = orig
    steps = 0
    if not orig["all_positive"] and budget:
        # Only touch failed cells' midsides. Recheck all incident cells,
        # including any previously valid neighbors sharing those edges.
        delta = mids - requested
        lengths = np.linalg.norm(delta, axis=1)
        movable = ~lock & (lengths > 0)
        fraction = np.zeros(len(mids))
        for step in range(1, 17):
            active = np.unique(idx[check["status"] != 1])
            active = active[movable[active] & (fraction[active] < 1)]
            if not len(active):
                break
            fraction[active] = np.minimum(1.0, fraction[active] + 1 / 16)
            amount = fraction[active] * np.minimum(1.0, budget / lengths[active])
            x[len(p) + active] = requested[active] + amount[:, None] * delta[active]
            check = audit_recursive(x, ten)
            steps = step
            if check["all_positive"]:
                break
    if not check["all_positive"]:
        raise ValueError("Tet10 has nonpositive or unresolved cells within midside constraints")
    movement = np.linalg.norm(x[len(p) :] - requested, axis=1)
    if movement.max() > budget * (1 + 1e-10) or np.any(movement[lock]):
        raise ValueError("midside relaxation exceeded constraints")
    report = dict(
        cells=len(t),
        shared_edge_nodes=len(unique),
        protected_edges=int(lock.sum()),
        initial_nonpositive=orig["sampled_nonpositive"],
        initial_unresolved=orig["unresolved"],
        moved_midsides=int(np.count_nonzero(movement)),
        steps=steps,
        max_target_departure=float(movement.max()),
        min_scaled_lower_bound=float(check["lower_bound_scaled"].min()),
    )
    return x, ten, check["lower_bound_scaled"], report


def export(source, out, *, prescription=None, max_relaxation_m=0.0):
    from .partition import _load

    source, out = Path(source), Path(out)
    if out.exists():
        raise ValueError("choose a new output directory")
    p, t, r, _, _, anatomy = _load(source)
    edges = targets = None
    if prescription is not None:
        with np.load(prescription, allow_pickle=False) as data:
            if set(data.files) != {"edges", "targets_m"}:
                raise ValueError("expected edges and targets_m")
            edges, targets = data["edges"], data["targets_m"]
    x, ten, bounds, report = elevate(
        p, t, r, edges=edges, targets=targets, max_relaxation=max_relaxation_m
    )
    fields = {"RegionID": [r], "ScaledDetLowerBound": [bounds]}
    if anatomy is not None:
        fields["AnatomyID"] = [anatomy]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "quadratic"
        root.mkdir()
        path = root / "quadratic.vtu"
        meshio.write_points_cells(path, x, [("tetra10", ten)], cell_data=fields)
        saved = _read(path)
        if (
            not np.array_equal(x, saved.points)
            or not np.array_equal(ten, saved.cells[0].data)
            or any(not np.array_equal(saved.cell_data[k][0], v[0]) for k, v in fields.items())
        ):
            raise ValueError("Tet10 readback mismatch")
        report.update(
            coordinate_unit="m",
            sha256=_hash(path),
            source_manifest_sha256=_hash(source / "manifest.json"),
            max_relaxation_m=max_relaxation_m,
        )
        if prescription is not None:
            report["prescription_sha256"] = _hash(prescription)
        _write_json(root / "quadratic.json", report)
        root.rename(out)
    return report
