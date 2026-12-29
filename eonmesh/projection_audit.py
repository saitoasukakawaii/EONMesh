"""Solve-free audit of MESH-49 reference projection candidates.

The audit shares the geometric intersection kernel but independently
integrates the P1 weak equations with degree-two tetrahedral quadrature.
It does not call the production projection or a global linear solver.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .bundle import _hash, _read
from .channel_transfer import projection_channels, projection_parts
from .config import load_json
from .conservative_projection import _validate, settings
from .conservative_remap import build_map, intersection_subtetrahedra
from .partition import _load
from .prolong import _arrays, _domain


def _field(value, size):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or a.ndim not in (1, 2) or a.shape[0] != size:
        raise ValueError("expected a real scalar or component projection field")
    if a.ndim == 1:
        a = a[:, None]
    a = a.astype(float)
    if not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("nonfinite or empty projection field")
    return a


def _coordinates(tet, points):
    # Three independent edge coordinates instead of the production
    # inverse of the augmented affine-basis matrix.
    xyz = np.linalg.solve((tet[1:] - tet[0]).T, (points - tet[0]).T).T
    return np.column_stack((1.0 - xyz.sum(axis=1), xyz))


def _relative(error, scale):
    if not np.isfinite(error).all() or not np.isfinite(scale).all():
        raise ValueError("nonfinite audit residual or scale")
    result = np.abs(error) / np.maximum(scale, np.finfo(float).tiny)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite relative audit residual")
    return result


def audit(source_points, source_cells, target_points, target_cells,
          source_values, candidate_values, config=None, *, channels=None):
    """Audit all target test functions and componentwise signed integrals.

    Each component is normalized separately, then each residual row by
    its own positive lumped measure. This prevents cross-component and
    large-cell masking. Returns recomputed evidence or raises ValueError.
    """
    cfg = settings({} if config is None else config)
    degree = cfg["degree"]
    p, t, sv = _validate(source_points, source_cells)
    q, u, tv = _validate(target_points, target_cells)
    a = _field(source_values, len(p) if degree else len(t))
    b = _field(candidate_values, len(q) if degree else len(u))
    if a.shape[1] != b.shape[1]:
        raise ValueError("projection component count differs")
    left, right, parts = projection_parts(t, u, channels, degree)
    amplitudes = {}
    for k, _, _, si, ti in parts:
        local = np.maximum(np.abs(a[si]).max(axis=0), np.abs(b[ti]).max(axis=0))
        divisor = np.where(local > 0, local, 1.0)
        a[si] /= divisor
        b[ti] /= divisor
        amplitudes[k] = local
    amplitude = np.max(list(amplitudes.values()), axis=0)

    overlap = build_map(p, t, left, q, u, right,
                        tolerance=cfg["coverage_tolerance"],
                        max_pairs=cfg["max_pair_checks"])
    if len(overlap.volumes) > cfg["max_intersections"]:
        raise ValueError("reference projection intersection budget exceeded")
    coverage = overlap.validate()
    rhs = np.zeros_like(b)
    if degree == 0:
        # Cellwise weak equation: V_j b_j = sum_i V_ij a_i.
        np.add.at(rhs, overlap.target, overlap.volumes[:, None] * a[overlap.source])
        lhs = tv[:, None] * b
        row_measure = tv
        sa, ta = a, b
        source_magnitude = np.abs(a)
    else:
        # Four equally weighted degree-two exact quadrature points on
        # each overlap subtetrahedron; the production path uses moments.
        alpha = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
        beta = (5.0 - np.sqrt(5.0)) / 20.0
        bary = np.full((4, 4), beta)
        np.fill_diagonal(bary, alpha)
        for i, j, measure in zip(overlap.source, overlap.target, overlap.volumes):
            pieces, volumes, origin, length = intersection_subtetrahedra(p[t[i]], q[u[j]])
            if not len(volumes) or not np.isclose(volumes.sum(), measure, rtol=2e-10, atol=0):
                raise ValueError("audit intersection subdivision differs")
            samples = np.einsum("ab,pbk->pak", bary, pieces).reshape(-1, 3)
            sp = _coordinates((p[t[i]] - origin) / length, samples)
            tp = _coordinates((q[u[j]] - origin) / length, samples)
            values = (sp @ a[t[i]]).reshape(-1, 4, a.shape[1])
            phi = tp.reshape(-1, 4, 4)
            rhs[u[j]] += np.einsum("p,pki,pkc->ic", volumes / 4, phi, values)
        # Apply the exact target mass action elementwise, no sparse solve.
        lhs = np.zeros_like(b)
        row_measure = np.zeros(len(q))
        local = tv[:, None, None] / 20 * (b[u].sum(axis=1)[:, None, :] + b[u])
        np.add.at(lhs, u.ravel(), local.reshape(-1, b.shape[1]))
        np.add.at(row_measure, u.ravel(), np.repeat(tv / 4, 4))
        sa, ta = a[t].mean(axis=1), b[u].mean(axis=1)
        source_magnitude = np.abs(a[t]).mean(axis=1)

    if not np.isfinite(row_measure).all() or np.any(row_measure <= 0):
        raise ValueError("invalid audit test-function measure")
    residual = _relative(lhs - rhs, row_measure[:, None]).max(axis=0)
    if np.any(residual > 1e-9):
        raise ValueError("projection weak residual exceeds componentwise tolerance")
    integral_error = np.zeros(a.shape[1])
    detail = {}
    for k, sm, tm, _, ti in parts:
        before, after = sv[sm] @ sa[sm], tv[tm] @ ta[tm]
        error = _relative(after - before, sv[sm] @ source_magnitude[sm])
        if np.any(error > cfg["integral_tolerance"]):
            raise ValueError("projection componentwise integral differs")
        integral_error = np.maximum(integral_error, error)
        if channels is not None:
            local = _relative(lhs[ti] - rhs[ti], row_measure[ti, None]).max(axis=0)
            detail[k] = dict(component_amplitude=amplitudes[k].tolist(),
                             component_relative_integral_error=error.tolist(),
                             component_max_normalized_weak_residual=local.tolist())
    return {
        **({"channels": detail} if detail else {}),
        "format": 1,
        "degree": degree,
        "components": a.shape[1],
        "source_cells": len(t),
        "target_cells": len(u),
        "intersection_pairs": len(overlap.volumes),
        "candidate_pairs": coverage["candidate_pairs"],
        "max_source_coverage_relative_error": coverage["source_max_relative_coverage_error"],
        "max_target_coverage_relative_error": coverage["target_max_relative_coverage_error"],
        "component_amplitude": amplitude.tolist(),
        "component_max_normalized_weak_residual": residual.tolist(),
        "component_relative_integral_error": integral_error.tolist(),
        "weak_residual_tolerance": 1e-9,
        "settings": cfg,
        "scope": "solve-free reference weak-form audit; shared intersection geometry, not ALE restart",
    }


def verify_export(source, target, field, output, config=None, *,
                  domain="all", name="u", displacement=None):
    """Reopen a MESH-49 export with caller-supplied field/settings identity.

    Original numerical receipt claims are not trusted; return a newly
    computed audit. Input manifests and source/output bytes must match
    the archived identities and remain unchanged throughout the replay.
    """
    source, target, field, output = (
        Path(x).resolve(strict=True) for x in (source, target, field, output)
    )
    receipt_path, result_path = output / "projection.json", output / "projection.vtu"
    paths = (source / "manifest.json", target / "manifest.json", field,
             result_path, receipt_path)
    identities = tuple(_hash(path) for path in paths)
    receipt = load_json(receipt_path)
    cfg = settings({} if config is None else config)
    keys = ("source_manifest_sha256", "target_manifest_sha256",
            "source_field_sha256", "projection_sha256")
    if (not isinstance(receipt, dict) or type(receipt.get("format")) is not int
            or receipt["format"] != 1 or receipt.get("degree") != cfg["degree"]
            or receipt.get("settings") != cfg or receipt.get("domain") != domain
            or receipt.get("field") != name
            or tuple(receipt.get(key) for key in keys) != identities[:4]):
        raise ValueError("projection receipt identity or expected settings differ")

    old, new = _load(source), _load(target)
    if old[-1] is not None or new[-1] is not None:
        raise ValueError("anatomical projection needs a separate subdomain contract")
    if (set(old[2]) != set(new[2]) or domain not in ("all", "fluid", "solid")
            or (domain == "all" and len(set(old[2])) != 1)):
        raise ValueError("audit one matching material domain at a time")
    p, t, _, _ = _domain(old, domain)
    q, u, _, _ = _domain(new, domain)
    degree = cfg["degree"]
    pf, cf = _arrays(field, p, t, [name] if degree else [],
                     [] if degree else [name], displacement, cfg["coordinate_tolerance_m"])
    mesh = _read(result_path)
    if (len(mesh.cells) != 1 or mesh.cells[0].type != "tetra"
            or not np.array_equal(mesh.points, q)
            or not np.array_equal(mesh.cells[0].data, u)):
        raise ValueError("projection output geometry differs from target")
    data = mesh.point_data if degree else mesh.cell_data
    if name not in data:
        raise ValueError("projection output field missing")
    candidate = data[name] if degree else data[name][0]
    groups = projection_channels(source, target, old, new, domain)
    evidence = audit(p, t, q, u, pf[name] if degree else cf[name], candidate, cfg, channels=groups)
    if identities != tuple(_hash(path) for path in paths):
        raise ValueError("projection inputs changed during audit")
    evidence.update(dict(zip(keys, identities[:4])))
    evidence.update(projection_receipt_sha256=identities[4], domain=domain, field=name,
                    displacement=displacement)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "target", "field", "output"):
        parser.add_argument(key)
    parser.add_argument("--settings")
    parser.add_argument("--domain", choices=("all", "fluid", "solid"), default="all")
    parser.add_argument("--field-name", default="u")
    parser.add_argument("--displacement")
    args = parser.parse_args()
    try:
        config = load_json(args.settings) if args.settings else None
        report = verify_export(args.source, args.target, args.field, args.output, config,
                               domain=args.domain, name=args.field_name,
                               displacement=args.displacement)
    except (ValueError, OSError, KeyError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
