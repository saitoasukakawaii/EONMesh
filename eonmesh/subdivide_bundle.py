"""Archive a nested Tet4 subdivision with sparse ancestry and optional field transfer."""

from pathlib import Path

import numpy as np

from .bundle_io import _consistent, _hash, _write_json
from .derived import staging, verify_tet, write_tet
from .schema import load_json
from .tet_subdivision import refine
from .topology import source_components
from .transform import _input


def prolong(field, parents):
    """Average two equal-weight endpoints or four parent corners, in construction order."""
    x, q = np.asarray(field), np.asarray(parents)
    if (
        x.ndim not in (1, 2)
        or x.size == 0
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or q.ndim != 2
        or q.shape[1] != 4
        or q.dtype.kind not in "iu"
        or np.any(q < 0)
        or np.any(q >= len(x) + np.arange(len(q))[:, None])
    ):
        raise ValueError("invalid P1 field or noncausal refinement ancestry")
    y = np.empty((len(x) + len(q), *x.shape[1:]))
    y[: len(x)] = x
    first = 0
    cap = np.maximum.accumulate(q.max(axis=1))
    while first < len(q):
        end = np.searchsorted(cap, len(x) + first)
        y[len(x) + first : len(x) + end] = y[q[first:end]].mean(axis=1)
        first = end
    if not np.isfinite(y).all():
        raise ValueError("nonfinite P1 prolongation")
    return y


def _audit(v, w, t, c, r, s, av, bv, cell):
    x = v.reshape(len(v), -1)
    y = w.reshape(len(w), -1)
    if not cell:
        x, y = x[t].mean(axis=1), y[c].mean(axis=1)
    errors = {}
    for region in np.unique(r):
        i, j = r == region, s == region
        lhs, rhs = av[i] @ x[i], bv[j] @ y[j]
        scale = av[i] @ np.abs(x[i])
        if not cell:
            # Avoid dividing by a vanishing element mean for cancelling linear data.
            scale = av[i] @ np.abs(v.reshape(len(v), -1)[t[i]]).mean(axis=1)
        delta = float((np.abs(lhs - rhs) / np.maximum(scale, 1e-300)).max())
        if not np.isfinite(delta) or delta > 1e-10:
            raise ValueError("nested transfer changed a regional integral")
        errors[str(int(region))] = delta
    return errors


def _compute(source, config, fields):
    identity = _hash(source / "manifest.json")
    p, t, r, a, tags, _ = _input(source)
    inputs = {}
    digest = None
    crease = isinstance(config, dict) and config.get("method") == "wall_crease"
    gap = isinstance(config, dict) and config.get("method") == "gap"
    groups = None
    wall_fields = {"wall_displacement_m", "wall_traction_Pa"}
    allowed = {"error", "nodal", "cell_density"}
    if crease:
        allowed |= wall_fields
    if fields is not None:
        digest = _hash(fields)
        with np.load(fields, allow_pickle=False) as z:
            if not z.files or len(z.files) != len(set(z.files)) or set(z.files) - allowed:
                raise ValueError("invalid subdivision NPZ")
            inputs = dict(z)
    if crease:
        from . import crease_refinement, crease_transfer

        if "error" in inputs:
            raise ValueError(
                "wall_crease selects wall edges and does not accept a cell error field"
            )
        if wall_fields.intersection(inputs) and not wall_fields.issubset(inputs):
            raise ValueError("supply both wall_displacement_m and wall_traction_Pa")
        data, history, report = crease_refinement.refine(p, t, r, a, tags, config)
        op = crease_transfer.build((p, t, r, a, tags), data, history, source_components(source))
        groups = op["regions"]
        if wall_fields.issubset(inputs):
            report["wall_transfer"] = crease_transfer.transfer(
                op, inputs["wall_displacement_m"], inputs["wall_traction_Pa"], history
            )
    elif gap:
        from . import gap_refinement
        from .channel_transfer import identify

        if "error" in inputs:
            raise ValueError("gap measurements select cells without a separate error field")
        groups = identify(p, t, r, a, tags, source_components(source))
        data, history, report = gap_refinement.refine(p, t, r, a, tags, groups, config)
        groups = np.where(groups, groups, r)
    else:
        data, history, report = refine(p, t, r, tags, config, error=inputs.get("error"))
    x, c, s, b, labels = data
    for key in ("nodal", "cell_density"):
        if key not in inputs:
            continue
        field = inputs[key]
        cell = key == "cell_density"
        if (
            field.ndim not in (1, 2)
            or field.size == 0
            or field.dtype.kind not in "iuf"
            or len(field) != (len(t) if cell else len(p))
            or not np.isfinite(field).all()
        ):
            raise ValueError("invalid subdivision field shape")
        out = field[history["cell_parent"]] if cell else prolong(field, history["node_parents"])
        report[key + "_integral_error"] = _audit(field, out, t, c, r, s, a.volumes, b.volumes, cell)
        if groups is not None and np.any(groups == 2):
            report[key + "_component_error"] = _audit(
                field, out, t, c, groups, groups[history["cell_parent"]], a.volumes, b.volumes, cell
            )
        history[key] = out
    if (digest and digest != _hash(fields)) or identity != _hash(source / "manifest.json"):
        raise ValueError("refinement input changed")
    report.update(format=1, source_manifest_sha256=identity, fields_sha256=digest)
    return data, history, report


def _check(dest, expected, report):
    if {p.name for p in dest.iterdir()} != {
        "mesh",
        "recipe.json",
        "mesh.npz",
        "refinement.json",
        "lineage.npz",
    }:
        raise ValueError("unexpected subdivision archive")
    with np.load(dest / "lineage.npz", allow_pickle=False) as z:
        if set(z.files) != set(expected) or any(
            z[k].dtype != v.dtype or not np.array_equal(z[k], v) for k, v in expected.items()
        ):
            raise ValueError("subdivision lineage or transferred fields differ")
    report.update(
        input_sha256=_hash(dest / "mesh.npz"),
        output_manifest_sha256=_hash(dest / "mesh" / "manifest.json"),
        lineage_sha256=_hash(dest / "lineage.npz"),
    )
    if not _consistent(load_json(dest / "refinement.json"), report):
        raise ValueError("subdivision report differs")
    return report


def export(source, settings, destination, fields=None):
    data, history, report = _compute(
        Path(source), settings, Path(fields) if fields is not None else None
    )
    with staging(destination) as stage:
        report.update(write_tet(stage, *data, fluid_components=source_components(source)))
        np.savez_compressed(stage / "lineage.npz", **history)
        report["lineage_sha256"] = _hash(stage / "lineage.npz")
        _write_json(stage / "refinement.json", report)
        _check(stage, history, report)
    return report


def verify(source, destination, fields=None):
    dest = Path(destination)
    cfg = load_json(dest / "refinement.json")["settings"]
    (p, t, r, _, tags), history, report = _compute(
        Path(source), cfg, Path(fields) if fields is not None else None
    )
    verify_tet(dest, (p, t, r, tags), fluid_components=source_components(source))
    return _check(dest, history, report)
