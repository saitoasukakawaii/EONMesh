"""Isolate startup drift and temporal resolution on one verified FSI mesh."""

import math
import shutil
from copy import deepcopy
from pathlib import Path

from . import fsi_study
from .bundle import _hash, _write_json
from .derived import staging
from .schema import keys, load_json, number
from .time_difference import difference
from .time_view import render


def _settings(options, spec, plan):
    keys(options, ("direction", "level", "periods"), ("steps_per_period",))
    direction, level = options["direction"], options["level"]
    if (
        not isinstance(direction, str)
        or direction not in plan
        or type(level) is not int
        or not 1 <= level <= len(plan[direction])
    ):
        raise ValueError("select a study direction and an existing one-based level")
    flow = spec["case"]["fsi"]
    count = round(spec["period_s"] / flow["dt"])
    completed, part = divmod(flow["steps"], count)
    if part:
        raise ValueError("source study must stop on a complete period")
    periods = options["periods"]
    if type(periods) is not int or periods < max(3, completed):
        raise ValueError("need at least three periods and the entire original horizon")
    grids = options.get("steps_per_period")
    if grids is None:
        grids = [count, count * 2, count * 4]
    if (
        not isinstance(grids, list)
        or len(grids) < 2
        or any(type(x) is not int or x < 2 for x in grids)
        or grids[0] != count
        or any(b <= a or b % a for a, b in zip(grids, grids[1:]))
    ):
        raise ValueError("use nested increasing steps per period starting at the source count")
    return dict(direction=direction, level=level, periods=periods, steps_per_period=grids)


def _source(path):
    before = {name: _hash(path / name) for name in ("settings.json", "runs.json")}
    fsi_study.verify(path)
    spec, receipt = (load_json(path / name) for name in before)
    if any(_hash(path / name) != digest for name, digest in before.items()):
        raise ValueError("source study changed during verification")
    return spec, receipt, before


def _copy_case(source, folder, recipe):
    mesh = source / "mesh"
    if mesh.is_symlink() or any(p.is_symlink() or not p.is_file() for p in mesh.iterdir()):
        raise ValueError("expected a flat mesh bundle of regular files")
    folder.mkdir()
    shutil.copytree(mesh, folder / "mesh")
    _write_json(folder / "recipe.json", recipe)


def _describe(cycle, spec):
    period = cycle.series[-1]["step"] // (len(cycle.series) - 1)
    m = cycle.measurements
    if m["max_stage_mass_residual"] > spec.get("max_stage_mass_residual", math.inf):
        raise ValueError("mass residual above study limit")
    return dict(
        period=period,
        measurements=m,
        quality_passed=m["cycle_min_quality"] >= spec.get("min_quality", 0),
    )


def _one(folder, spec, reference, *, save):
    """Keep at most the source-horizon and two adjacent periods in memory."""
    previous = None
    initial = None
    periods = []
    changes = []
    startup = []
    flow = spec["case"]["fsi"]
    steps = flow["steps"] // spec["periods"]
    limits = spec["tolerances"]
    for cycle in fsi_study._cycles(
        folder, spec["case"], spec["period_s"], all_periods=True, startup=startup
    ):
        row = _describe(cycle, spec)
        periods.append(row)
        if previous is not None:
            changes.append(
                dict(through_period=row["period"], **difference(previous, cycle, limits))
            )
        if row["period"] == spec["source_periods"]:
            initial = cycle
        previous = cycle
    if initial is None or len(periods) != spec["periods"] - 1 or not changes:
        raise ValueError("missing sampled solver periods")
    fsi_study._archive_cycle(folder, previous, save=save)
    ramp = number(flow.get("inlet", {}).get("ramp_time", 0), "ramp time", positive=False)
    after_ramp = ramp <= (spec["periods"] - 2) * spec["period_s"]
    entry = dict(
        steps_per_period=steps,
        time_step_s=flow["dt"],
        periods=periods,
        startup=startup,
        changes=changes,
        source_horizon_to_last=difference(initial, previous, limits),
        final_pair_after_ramp=after_ramp,
        final_pair_passed=after_ramp
        and changes[-1]["passed"]
        and all(row["quality_passed"] for row in periods[-2:]),
        last_series=previous.series,
    )
    if reference is not None:
        entry["source_reproduction"] = difference(reference, initial, limits)
    return entry, previous


def _compare(source, dest, options, *, solver=None, timeout=300):
    """Run and replay use the same measurement and comparison path."""
    save = solver is not None
    spec, receipt, digests = _source(source)
    plan = receipt["plan"]
    cfg = _settings(options, spec, plan)
    item = plan[cfg["direction"]][cfg["level"] - 1]
    name = item["run"]
    original = source / name
    expected = receipt["runs"][name]["sha256"]
    identity = receipt["solver_sha256"]
    if save and _hash(solver) != identity:
        raise ValueError("time study needs the original EONSim executable")
    # Hold source dt exactly on the first grid, including roundoff in its JSON value.
    dt = spec["case"]["fsi"]["dt"]
    source_count = cfg["steps_per_period"][0]
    spec.update(periods=cfg["periods"], source_periods=spec["case"]["fsi"]["steps"] // source_count)
    report = dict(
        format=1,
        source_sha256=digests,
        solver_sha256=identity,
        source_run=name,
        source_periods=spec["source_periods"],
        period_s=spec["period_s"],
        min_quality=spec.get("min_quality", 0),
        tolerances=spec["tolerances"],
        settings=cfg,
        grids=[],
        refinements=[],
    )
    previous = None
    files = {}
    for n in cfg["steps_per_period"]:
        sub = deepcopy(spec)
        sub["case"]["fsi"].update(dt=dt / (n // source_count), steps=n * cfg["periods"])
        folder = dest / f"steps-{n}"
        if save:
            _copy_case(original, folder, item["recipe"])
            if _hash(folder / "mesh/manifest.json") != expected["mesh/manifest.json"]:
                raise ValueError("source mesh changed during copy")
            fsi_study._solve(solver, folder, sub, timeout)
        if (
            _hash(folder / "mesh/manifest.json") != expected["mesh/manifest.json"]
            or load_json(folder / "recipe.json") != item["recipe"]
            or load_json(folder / "case.json") != fsi_study._solver_case(folder, sub)
        ):
            raise ValueError("temporal grid changed mesh or solver controls")
        reference = None
        if previous is None:
            reference = next(
                fsi_study._cycles(original, spec["case"], spec["period_s"], trace_motion=True)
            )
        entry, cycle = _one(folder, sub, reference, save=save)
        files[folder.name] = fsi_study._files(folder)
        if previous is not None:
            report["refinements"].append(
                dict(
                    coarse_steps=len(previous.series) - 1,
                    fine_steps=n,
                    **difference(previous, cycle, spec["tolerances"]),
                )
            )
        report["grids"].append(entry)
        previous = cycle
    if save and _hash(solver) != identity:
        raise ValueError("solver changed during time study")
    if any(_hash(source / key) != value for key, value in digests.items()):
        raise ValueError("source study changed during comparison")
    report.update(
        source_reproduced=report["grids"][0]["source_reproduction"]["passed"],
        periods_passed=all(g["final_pair_passed"] for g in report["grids"]),
        refinement_passed=report["refinements"][-1]["passed"],
    )
    report["passed"] = all(
        report[key] for key in ("source_reproduced", "periods_passed", "refinement_passed")
    )
    return report, files


def run(source, out, solver, options, *, timeout=300.0):
    exe = Path(solver).resolve(strict=True)
    with staging(out) as stage:
        report, files = _compare(
            Path(source), stage, options, solver=exe, timeout=number(timeout, "timeout")
        )
        _write_json(stage / "settings.json", report["settings"])
        _write_json(stage / "files.json", files)
        _write_json(stage / "comparison.json", report)
        (stage / "index.html").write_bytes(render(report).encode())
    return report


def verify(source, directory):
    root = Path(directory)
    cfg = load_json(root / "settings.json")
    report, files = _compare(Path(source), root, cfg)
    if (
        files != load_json(root / "files.json")
        or report != load_json(root / "comparison.json")
        or cfg != report["settings"]
        or (root / "index.html").read_bytes() != render(report).encode()
    ):
        raise ValueError("temporal study differs from saved fields or source")
    return report
