"""Directional refinement studies for measured CFD/FSI quantities."""

import numpy as np

from .schema import keys, number

DIRECTIONS = ("tangential", "normal", "core")


def shear_cycle(times_s, shear_pa):
    """Trapezoidal time averages on matched traces, with both cycle endpoints."""
    t, w = map(np.asarray, (times_s, shear_pa))
    if (
        t.ndim != 1
        or len(t) < 3
        or w.ndim < 2
        or w.shape[0] != len(t)
        or w.shape[-1] != 3
        or any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (t, w))
    ):
        raise ValueError("invalid wall shear time series")
    dt = np.diff(t.astype(float))
    if np.any(dt <= 0):
        raise ValueError("sample times must increase")
    weights = (np.r_[dt, 0] + np.r_[0, dt]) / (2 * dt.sum())
    mean = np.tensordot(weights, w, axes=1)
    tawss = np.tensordot(weights, np.linalg.norm(w, axis=-1), axes=1)
    valid = tawss > 0
    ratio = np.divide(
        np.linalg.norm(mean, axis=-1), tawss, out=np.full_like(tawss, np.nan), where=valid
    )
    return dict(TAWSS_Pa=tawss, OSI=np.clip(0.5 * (1 - ratio), 0, 0.5), OSI_defined=valid)


def _measurement(level, names):
    keys(level, ("case", "spacing_mm", "cells", "solve_seconds", "qoi", "cycle_min_quality"))
    case = level["case"]
    keys(case, ("geometry", "boundary_conditions", "time_step_s", "solver_tolerance"))
    for name in ("geometry", "boundary_conditions"):
        if not isinstance(case[name], str) or not case[name].strip():
            raise ValueError("case identifiers must be nonempty strings")
    for name in ("time_step_s", "solver_tolerance"):
        number(case[name], name)
    keys(level["spacing_mm"], DIRECTIONS)
    for name in DIRECTIONS:
        number(level["spacing_mm"][name], name)
    if type(level["cells"]) is not int or level["cells"] <= 0:
        raise ValueError("invalid volume cell count")
    number(level["solve_seconds"], "solve_seconds")
    if number(level["cycle_min_quality"], "cycle_min_quality") > 1:
        raise ValueError("quality must be in (0,1]")
    keys(level["qoi"], names)
    for name, value in level["qoi"].items():
        number(value, name, positive=False)
        if (name == "OSI" and not 0 <= value <= 0.5) or (name == "TAWSS_Pa" and value < 0):
            raise ValueError("invalid shear quantity")


def compare(spec):
    """Compare each family with its own finest observation. No fitted error order."""
    keys(spec, ("tolerances", "families"), ("min_quality",))
    limits = spec["tolerances"]
    if not isinstance(limits, dict) or not limits:
        raise ValueError("specify at least one QoI tolerance")
    for name, pair in limits.items():
        keys(pair, ("absolute", "relative"))
        if any(number(v, name, positive=False) < 0 for v in pair.values()):
            raise ValueError("tolerances must be nonnegative")
    families = spec["families"]
    keys(families, (), DIRECTIONS)
    if not families:
        raise ValueError("at least one refinement family required")
    floor = number(spec.get("min_quality", 0), "min_quality", positive=False)
    if not 0 <= floor <= 1:
        raise ValueError("invalid min_quality")
    case = None
    result = {}
    for direction, levels in families.items():
        if not isinstance(levels, list) or len(levels) < 3:
            raise ValueError("need three or more levels per direction")
        for i, row in enumerate(levels):
            _measurement(row, limits.keys())
            if case is None:
                case = row["case"]
            if row["case"] != case:
                raise ValueError("inconsistent geometry, boundary conditions or solver controls")
            if i:
                last = levels[i - 1]
                for key in DIRECTIONS:
                    a, b = last["spacing_mm"][key], row["spacing_mm"][key]
                    if (
                        (key != direction and a != b)
                        or (key == direction and a <= b)
                        or row["cells"] <= last["cells"]
                    ):
                        raise ValueError(f"not a controlled {direction} refinement")
        rows = []
        finest = levels[-1]["qoi"]
        for level in levels:
            delta = {}
            for name, pair in limits.items():
                value = level["qoi"][name]
                ref = finest[name]
                error = abs(value - ref)
                threshold = pair["absolute"] + pair["relative"] * abs(ref)
                delta[name] = dict(
                    absolute=error,
                    relative=error / abs(ref) if ref else None,
                    limit=threshold,
                    passed=error <= threshold,
                )
            rows.append(
                dict(
                    cells=level["cells"],
                    spacing_mm=level["spacing_mm"],
                    solve_seconds=level["solve_seconds"],
                    qoi=level["qoi"],
                    cycle_min_quality=level["cycle_min_quality"],
                    differences=delta,
                    passed=level["cycle_min_quality"] >= floor
                    and all(v["passed"] for v in delta.values()),
                )
            )
        # Require every subsequent observed level to pass as well.
        first = next((i for i in range(len(rows) - 1) if all(r["passed"] for r in rows[i:])), None)
        result[direction] = dict(
            levels=rows, passed=first is not None, first_passing_level_zero_based=first
        )
    return dict(
        format=1,
        case=case,
        families=result,
        min_quality=floor,
        tolerances=limits,
        passed=all(v["passed"] for v in result.values()),
        scope="differences to finest observed mesh in each supplied direction",
    )
