"""Three-level directional diagnostics on unequal actual spacings."""

import math
import sys
from pathlib import Path

from .bundle_io import _hash, _write_json
from .derived import staging
from .mesh_study import compare
from .schema import load_json
from .study_view import render


def fit(spacing, values):
    """Fit q(h)=Q+C*h**p for a coarse-to-fine triple, when identifiable.

    Writing a=log(h0/h1), b=log(h1/h2), the ratio of consecutive
    differences is expm1(p*a)/(1-exp(-p*b)). It increases strictly from
    a/b for positive p. Work in the log domain, including for small steps.
    """
    h0, h1, h2 = map(float, spacing)
    q0, q1, q2 = map(float, values)
    if not h0 > h1 > h2 > 0 or not all(map(math.isfinite, (h0, h1, h2, q0, q1, q2))):
        raise ValueError("expected three finite observations at decreasing positive spacings")
    d0, d1 = q0 - q1, q1 - q2
    if not all(map(math.isfinite, (d0, d1))):
        raise ValueError("nonfinite changes between refinement levels")
    eps = 64 * sys.float_info.epsilon
    residual = eps * max(abs(q0), abs(q1), abs(q2))
    if max(abs(d0), abs(d1)) <= residual:
        return dict(status="constant")
    if min(abs(d0), abs(d1)) <= residual:
        return dict(status="plateau")
    if (d0 > 0) != (d1 > 0):
        return dict(status="reversal")
    a, b = math.log(h0) - math.log(h1), math.log(h1) - math.log(h2)
    if min(a, b) < 1e-7:
        return dict(status="unresolved_spacing")
    observed = math.log(abs(d0)) - math.log(abs(d1))
    if observed <= math.log(a / b) + eps:
        return dict(status="no_positive_order")

    def ratio(p):
        return p * a + math.log(-math.expm1(-p * a)) - math.log(-math.expm1(-p * b))

    lo, hi = 0.0, 64.0
    if observed > ratio(hi):
        return dict(status="unresolved_order")
    for _ in range(80):
        mid = (lo + hi) / 2
        if ratio(mid) < observed:
            lo = mid
        else:
            hi = mid
    order = (lo + hi) / 2
    if order * b < 1e-7:
        return dict(status="unresolved_order")
    step = -d1 * math.exp(-order * b) / (-math.expm1(-order * b))
    limit = q2 + step
    if not math.isfinite(limit) or not math.isfinite(step):
        return dict(status="unresolved_order")
    return dict(status="power_law", order=order, extrapolated=limit, fine_correction=step)


def analyze(comparison):
    """Retain the observed acceptance test independently of fitted quantities."""
    result = {}
    for direction, family in comparison["families"].items():
        levels = family["levels"]
        h = [r["spacing_mm"][direction] for r in levels]
        quality = [r["cycle_min_quality"] for r in levels]
        metrics = {}
        for name in comparison["tolerances"]:
            y = [row["qoi"][name] for row in levels]
            windows = [
                dict(first_level_index=i, **fit(h[i : i + 3], y[i : i + 3]))
                for i in range(len(y) - 2)
            ]
            last = windows[-1]
            delta = [float(v - u) for u, v in zip(y, y[1:])]
            allowed = levels[-1]["differences"][name]["limit"]
            observed = [row["differences"][name]["passed"] for row in levels]
            first = next((i for i in range(len(y) - 1) if all(observed[i:])), None)
            item = dict(
                values=y,
                adjacent_change=delta,
                limit_at_finest=allowed,
                first_within_limit_index=first,
                last_pair_within_limit=observed[-2],
                reversals=sum(w["status"] == "reversal" for w in windows),
                windows=windows,
            )
            if "order" in last:
                item["correction_within_limit"] = abs(last["fine_correction"]) <= allowed
                if len(windows) > 1 and "order" in windows[-2]:
                    item["order_change"] = last["order"] - windows[-2]["order"]
            metrics[name] = item
        result[direction] = dict(
            spacing_mm=h,
            cells=[v["cells"] for v in levels],
            solve_seconds=[v["solve_seconds"] for v in levels],
            quality=quality,
            finest_quality_ratio=quality[-1] / quality[0],
            minimum_quality=min(quality),
            below_quality_floor=[i for i, v in enumerate(quality) if v < comparison["min_quality"]],
            observed_passed=family["passed"],
            quantities=metrics,
        )
    return dict(
        format=1,
        observed_passed=comparison["passed"],
        quality_floor=comparison["min_quality"],
        families=result,
    )


def _compute(source):
    source = Path(source)
    if source.is_dir():
        from .fsi_study import verify as remeasure

        paths = [
            source / name
            for name in ("settings.json", "runs.json", "observations.json", "comparison.json")
        ]
        digest = {p.name: _hash(p) for p in paths}
        result = analyze(remeasure(source))
        if digest != {p.name: _hash(p) for p in paths}:
            raise ValueError("study changed during trend analysis")
        result.update(source_type="solver_fields", source_sha256=digest)
    else:
        digest = _hash(source)
        result = analyze(compare(load_json(source)))
        if _hash(source) != digest:
            raise ValueError("study observations changed")
        result.update(source_type="observations", source_sha256=digest)
    return result


def _verify(root, result, html):
    if any(p.is_symlink() or not p.is_file() for p in root.iterdir()) or {
        p.name for p in root.iterdir()
    } != {"trends.json", "index.html"}:
        raise ValueError("unexpected trend archive files")
    if (root / "index.html").read_bytes() != html.encode("utf8"):
        raise ValueError("trend view differs from the study")
    report = dict(result, view_sha256=_hash(root / "index.html"))
    if load_json(root / "trends.json") != report:
        raise ValueError("trend report differs from the study")
    return report


def export(source, out):
    result = _compute(source)
    html = render(result)
    with staging(out) as stage:
        (stage / "index.html").write_bytes(html.encode("utf8"))
        _write_json(stage / "trends.json", dict(result, view_sha256=_hash(stage / "index.html")))
        return _verify(stage, result, html)


def verify(source, out):
    result = _compute(source)
    return _verify(Path(out), result, render(result))
