"""MESH-51: conservative P1 velocity transfer at a fixed ALE time.

A single constant-density fluid domain, with unchanged triangulated reference
and current exterior traces. The source and target interior may be nonnested.
This is a neutral spatial transfer, not a native FSI restart.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import p1_projection as p1
from .config import keys, load_json, number
from .conservative_remap import build_map
from .quality import analyze


def settings(config):
    keys(config, (), ("density", "coverage_tolerance", "max_pairs", "min_jacobian"))
    density = number(config.get("density", 1.0), "density")
    tol = number(config.get("coverage_tolerance", 2e-9), "coverage_tolerance")
    limit = number(config.get("min_jacobian", 1e-8), "min_jacobian")
    pairs = config.get("max_pairs", 1000000)
    if tol > 1e-8 or type(pairs) is not int or not 1 <= pairs <= 20000000:
        raise ValueError("invalid ALE overlap tolerance or work bound")
    return dict(density=density, coverage_tolerance=tol, max_pairs=pairs,
                min_jacobian=limit)


def _coordinates(values):
    x = np.asarray(values)
    if x.dtype.kind not in "iuf" or x.ndim != 2 or x.shape[1:] != (3,):
        raise ValueError("expected real three-dimensional coordinates")
    x = x.astype(float)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite coordinate")
    return x


def _geometry(reference, current, cells, cfg):
    X, x, t = _coordinates(reference), _coordinates(current), np.asarray(cells)
    if X.shape != x.shape:
        raise ValueError("reference and current node identity differs")
    labels = np.full(len(t), 10, dtype=np.int64)
    a, b = analyze(X, t, labels), analyze(x, t, labels)
    J = b.volumes / a.volumes
    if not np.isfinite(J).all() or np.any(J < cfg["min_jacobian"]):
        raise ValueError("ALE deformation Jacobian below minimum")
    return X, x, t, labels, a, b, J


def _trace(a, b):
    """Find exact boundary node correspondence using reference coordinates.

    Also require the same oriented triangulation and identical current
    positions of those nodes, independent of numbering.
    """
    def collect(g):
        X, x, _, _, ref, _, _ = g
        faces = ref.faces[ref.neighbors < 0]
        ids = np.unique(faces)
        lookup = {tuple(X[i]): int(i) for i in ids}
        if not len(ids) or len(lookup) != len(ids):
            raise ValueError("ambiguous ALE exterior trace")
        def oriented(face):
            k = [tuple(X[i]) for i in face]
            start = min(range(3), key=k.__getitem__)
            return tuple(k[start:] + k[:start])
        return lookup, {oriented(face) for face in faces}

    left, lf = collect(a)
    right, rf = collect(b)
    if left.keys() != right.keys() or lf != rf:
        raise ValueError("ALE reference exterior triangulation changed")
    ids = np.array(sorted(right.values()), dtype=np.intp)
    source_ids = np.array([left[tuple(b[0][i])] for i in ids], dtype=np.intp)
    if not np.array_equal(a[1][source_ids], b[1][ids]):
        raise ValueError("ALE current exterior trace changed")
    return ids, source_ids


def _prepare(old_reference, old_current, old_cells, new_reference, new_current,
             new_cells, velocity, config):
    cfg = settings({} if config is None else config)
    a = _geometry(old_reference, old_current, old_cells, cfg)
    b = _geometry(new_reference, new_current, new_cells, cfg)
    v = np.asarray(velocity)
    if v.dtype.kind not in "iuf" or v.shape != (len(a[0]), 3):
        raise ValueError("expected a real nodal P1 velocity with three components")
    v = v.astype(float)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite source velocity")
    ids, source_ids = _trace(a, b)
    # Verify reference coverage as well; never substitute reference
    # measures for the actual current-configuration momentum measures.
    ref = build_map(a[0], a[2], a[3], b[0], b[2], b[3],
                    tolerance=cfg["coverage_tolerance"], max_pairs=cfg["max_pairs"])
    # Normalize by each source component separately for the KKT solve.
    # The all-zero component remains exactly zero.
    scale = np.max(np.abs(v), axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    vn = v / scale
    operands = (a[1], a[2], a[3], b[1], b[2], b[3], vn)
    return cfg, a, b, v, ids, source_ids, scale, operands, ref.validate()


def _diagnostics(prepared, result):
    cfg, a, b, v, ids, source_ids, _, _, reference = prepared
    w = np.asarray(result)
    if w.dtype.kind not in "iuf" or w.shape != (len(b[0]), 3):
        raise ValueError("invalid target velocity shape or dtype")
    w = w.astype(float)
    if not np.isfinite(w).all() or not np.array_equal(w[ids], v[source_ids]):
        raise ValueError("nonfinite velocity or changed prescribed trace")

    def integrals(g, velocity):
        vol = g[5].volumes
        nodal = velocity[g[2]]
        momentum = cfg["density"] * (vol @ nodal.mean(axis=1))
        magnitude = cfg["density"] * (vol @ np.abs(nodal).mean(axis=1))
        # Exact P1 kinetic energy: integral |u|^2 with consistent mass.
        energy = cfg["density"] * 0.5 * float(
            vol @ ((np.sum(nodal * nodal, axis=(1, 2)) +
                    np.sum(nodal.sum(axis=1)**2, axis=1)) / 20.0))
        total = float(vol.sum())
        mass = cfg["density"] * total
        if not np.isfinite(np.r_[momentum, magnitude, energy, total, mass]).all() or mass <= 0:
            raise ValueError("invalid current physical integral")
        return dict(current_volume=total, mass=mass, momentum=momentum.tolist(),
                    momentum_absolute_scale=magnitude.tolist(), kinetic_energy=energy,
                    min_jacobian=float(g[6].min()), max_jacobian=float(g[6].max()))

    before, after = integrals(a, v), integrals(b, w)
    dv = abs(after["current_volume"] / before["current_volume"] - 1.0)
    error = np.abs(np.asarray(after["momentum"]) - before["momentum"])
    magnitude = np.asarray(before["momentum_absolute_scale"])
    # A source component that vanishes identically has zero target
    # momentum tolerance, rather than being masked by other components.
    if (not np.isfinite(error).all() or dv > cfg["coverage_tolerance"]
            or np.any(error > (cfg["coverage_tolerance"] + 1e-12) * magnitude)):
        raise ValueError("current mass or momentum conservation failed")
    relative = np.divide(error, magnitude, out=np.zeros_like(error), where=magnitude > 0)
    return dict(format=1, settings=cfg, source_cells=len(a[2]), target_cells=len(b[2]),
                prescribed_trace_nodes=len(ids), reference_coverage=reference,
                before=before, after=after, current_mass_relative_error=dv,
                current_momentum_relative_error=relative.tolist(),
                kinetic_energy_change=after["kinetic_energy"] - before["kinetic_energy"],
                scope="constant-density current fluid P1 velocity; not divergence-free or native restart")


def project_velocity(old_reference, old_current, old_cells, new_reference,
                     new_current, new_cells, velocity, config=None):
    """Return target velocity, normalized KKT multipliers and physical report."""
    data = _prepare(old_reference, old_current, old_cells, new_reference,
                    new_current, new_cells, velocity, config)
    cfg, _, _, v, ids, source_ids, scale, operands, _ = data
    target, lam, info = p1.project(
        *operands, fixed_nodes=ids, fixed_values=operands[-1][source_ids],
        tolerance=cfg["coverage_tolerance"], max_pairs=cfg["max_pairs"])
    result = target * scale
    # Recover the original prescribed values bit-for-bit after rescaling.
    result[ids] = v[source_ids]
    report = _diagnostics(data, result)
    report["current_projection"] = info
    return result, lam, report


def audit_velocity(old_reference, old_current, old_cells, new_reference,
                   new_current, new_cells, velocity, result, multipliers, config=None):
    """Rebuild reference/current overlap and audit KKT without a global solve.

    Uses the existing shared geometry and cross-mass assembly. In addition to
    the production KKT test, checks each free row against its own positive
    lumped current mass. No original numerical receipt is trusted.
    """
    data = _prepare(old_reference, old_current, old_cells, new_reference,
                    new_current, new_cells, velocity, config)
    cfg, _, _, _, ids, source_ids, scale, operands, _ = data
    report = _diagnostics(data, result)
    normalized = np.asarray(result, dtype=float) / scale
    lam = np.asarray(multipliers)
    if lam.shape != (1, 3) or lam.dtype.kind not in "iuf" or not np.isfinite(lam).all():
        raise ValueError("invalid normalized ALE KKT multipliers")
    lam = lam.astype(float)
    fixed = operands[-1][source_ids]
    args = p1._inputs(*operands, ids, fixed)
    overlap = p1.build_projection(*operands[:6], tolerance=cfg["coverage_tolerance"],
                                  max_pairs=cfg["max_pairs"])
    system = p1._system(args, overlap)
    info = p1._audit_solution(args, system, normalized, lam, cfg["coverage_tolerance"])
    mass, rhs, B, _, free, _ = system
    residual = mass @ normalized - rhs + B.T @ lam
    row_measure = np.asarray(mass.sum(axis=1)).ravel()
    if not np.isfinite(row_measure).all() or np.any(row_measure <= 0):
        raise ValueError("invalid ALE current test-function measure")
    error = (np.max(np.abs(residual[free]) / row_measure[free, None], axis=0)
             if len(free) else np.zeros(3))
    if not np.isfinite(error).all() or np.any(error > 1e-9):
        raise ValueError("ALE componentwise free-row weak residual failed")
    report["current_projection"] = info
    report["normalized_free_row_residual"] = error.tolist()
    return report


def _read_inputs(source, target):
    def read(path, required):
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != set(required) | {"format"}:
                raise ValueError("unexpected ALE NPZ schema")
            version = f["format"]
            if version.shape != () or version.dtype.kind not in "iu" or int(version) != 1:
                raise ValueError("unsupported ALE NPZ format")
            return [f[k] for k in required]
    names = ("reference_points", "current_points", "cells")
    a = read(source, names + ("velocity",))
    b = read(target, names)
    return (*a[:3], *b, a[3])


def _hashes(source, target):
    from .bundle import _hash
    return {"source_sha256": _hash(source), "target_sha256": _hash(target)}


def export(source, target, destination, config=None):
    """Publish source-bound neutral NPZ and recomputed JSON audit atomically."""
    from .bundle import _hash, _write_json
    source, target = (Path(x).resolve(strict=True) for x in (source, target))
    out = Path(destination).absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    cfg = settings({} if config is None else config)
    identity = _hashes(source, target)
    args = _read_inputs(source, target)
    result, lam, _ = project_velocity(*args, cfg)
    report = audit_velocity(*args, result, lam, cfg)
    if _hashes(source, target) != identity:
        raise ValueError("ALE source or target changed")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".ale-velocity-") as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        candidate = stage / "velocity.npz"
        np.savez_compressed(candidate, format=np.array(1), velocity=result,
                            normalized_multipliers=lam)
        report.update(identity, velocity_sha256=_hash(candidate), native_restart_compatible=False)
        _write_json(stage / "ale-velocity.json", report)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        if _hashes(source, target) != identity:
            raise ValueError("ALE source or target changed")
        stage.rename(out)
    return report


def verify(source, target, directory, config=None):
    from .bundle import _hash
    source, target, directory = (Path(x).resolve(strict=True) for x in (source, target, directory))
    cfg = settings({} if config is None else config)
    candidate = directory / "velocity.npz"
    receipt = directory / "ale-velocity.json"
    identity = _hashes(source, target)
    output_hash, receipt_hash = _hash(candidate), _hash(receipt)
    saved = load_json(receipt)
    if (not isinstance(saved, dict) or type(saved.get("format")) is not int
            or saved["format"] != 1 or saved.get("settings") != cfg
            or saved.get("native_restart_compatible") is not False
            or saved.get("velocity_sha256") != output_hash
            or any(saved.get(k) != v for k, v in identity.items())):
        raise ValueError("ALE candidate identity or expected settings differ")
    with np.load(candidate, allow_pickle=False) as f:
        if set(f.files) != {"format", "velocity", "normalized_multipliers"}:
            raise ValueError("invalid ALE result schema")
        version = f["format"]
        if version.shape != () or version.dtype.kind not in "iu" or int(version) != 1:
            raise ValueError("invalid ALE result format")
        v, lam = f["velocity"], f["normalized_multipliers"]
    report = audit_velocity(*_read_inputs(source, target), v, lam, cfg)
    if (_hashes(source, target) != identity or _hash(candidate) != output_hash
            or _hash(receipt) != receipt_hash):
        raise ValueError("ALE inputs changed during audit")
    return dict(report, **identity, velocity_sha256=output_hash, native_restart_compatible=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("project", "verify"))
    for name in ("source", "target", "output"):
        parser.add_argument(name)
    parser.add_argument("--settings")
    args = parser.parse_args()
    cfg = load_json(args.settings) if args.settings else None
    try:
        operation = export if args.mode == "project" else verify
        report = operation(args.source, args.target, args.output, cfg)
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
