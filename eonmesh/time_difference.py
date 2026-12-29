"""Period and time-step comparisons on exactly the same material wall."""

import math

import numpy as np


def _on_grid(samples, steps):
    """Evaluate the coarse P1 history at every fine phase, retaining the endpoints."""
    n = len(samples) - 1
    if n < 1 or steps % n:
        raise ValueError("time grids must be nested")
    if steps == n:
        return samples
    i, j = np.divmod(np.arange(steps + 1), steps // n)
    t = (j / (steps // n)).reshape((-1,) + (1,) * (samples.ndim - 1))
    return samples[i] + t * (samples[np.minimum(i + 1, n)] - samples[i])


def _power(x, area=None, triangles=None):
    """Squared spatial norm for each instant. Linear triangle mass is consistent."""
    if area is None:
        return x**2
    square = np.einsum("tij,tij->ti", x, x)
    if triangles is not None:
        a, b, c = triangles.T
        total = x[:, a] + x[:, b] + x[:, c]
        square = (
            square[:, a] + square[:, b] + square[:, c] + np.einsum("tij,tij->ti", total, total)
        ) / 12
    return np.average(square, axis=1, weights=area)


def _rms(x, area=None, triangles=None):
    """Exact integral of a squared P1 waveform, with equal phase intervals."""
    endpoint = _power(x, area, triangles)
    summed = _power(x[:-1] + x[1:], area, triangles)
    return math.sqrt(float(np.mean(endpoint[:-1] + endpoint[1:] + summed)) / 6)


def _test(error, reference, tolerance):
    limit = tolerance["absolute"] + tolerance["relative"] * abs(reference)
    if not all(math.isfinite(x) for x in (error, reference, limit)):
        raise ValueError("nonfinite time comparison")
    return dict(error=error, reference=reference, limit=limit, passed=error <= limit)


def _signal(cycle, name):
    if name == "wall_displacement_m":
        return cycle.displacement, cycle.area, cycle.triangles
    if name == "TAWSS_Pa":
        return cycle.shear, cycle.area, None
    return np.array([s[name] for s in cycle.series]), None, None


def difference(coarse, fine, tolerances):
    """Compare observations, reference-area fields and entire normalized waveforms."""
    if not all(
        np.array_equal(getattr(coarse, key), getattr(fine, key))
        for key in ("points", "triangles", "area")
    ):
        raise ValueError("temporal comparisons need identical reference walls")
    if (len(fine.series) - 1) % (len(coarse.series) - 1):
        raise ValueError("time grids must be nested")
    result = {}
    for name, tol in tolerances.items():
        left = coarse.measurements["qoi"][name]
        right = fine.measurements["qoi"][name]
        obs = _test(abs(left - right), right, tol)
        obs["value"] = left
        row = dict(observation=obs)
        if name in ("TAWSS_Pa", "OSI"):
            mask = np.ones(len(fine.area), dtype=bool)
            if name == "OSI":
                a, b = coarse.fields["OSI_defined"], fine.fields["OSI_defined"]
                mask = a & b
                row["validity"] = dict(
                    shared_area_fraction=float(fine.area[mask].sum() / fine.area.sum()),
                    passed=np.array_equal(a, b),
                )
            if mask.any():
                area = fine.area[mask]
                x, y = coarse.fields[name][mask], fine.fields[name][mask]
                error = math.sqrt(np.average((x - y) ** 2, weights=area))
                row["wall_rms"] = _test(error, math.sqrt(np.average(y**2, weights=area)), tol)
        if name != "OSI":
            x, _, _ = _signal(coarse, name)
            y, area, triangles = _signal(fine, name)
            delta = _on_grid(x, len(y) - 1) - y
            row["waveform_rms"] = _test(_rms(delta, area, triangles), _rms(y, area, triangles), tol)
        row["passed"] = all(item["passed"] for item in row.values())
        result[name] = row
    return dict(quantities=result, passed=all(item["passed"] for item in result.values()))
