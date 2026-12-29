"""Run real fixed-step EONSim cases and compare last-cycle mesh observations."""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np

from .ale_motion import segment_minimum
from .bundle import _consistent, _hash, _write_json, build
from .bundle_io import _read
from .derived import staging
from .domains import interface_pairs, split
from .fsi_estimate import _field, _gradient
from .mesh_study import DIRECTIONS, compare, shear_cycle
from .partition import _load
from .quality import _metrics
from .schema import SCALES, WALL, is_outlet, keys, load_json, number
from .swept_contact import check_swept


def _area(p, f):
    a, b, c = p[f.T]
    return np.cross(b - a, c - a) / 2


def _fluid(domain, xyz, u, pressure, mu, owners):
    """P1 integration in current coordinates, shear in a material face frame."""
    faces = domain.faces
    area = _area(xyz, faces)
    measure = np.linalg.norm(area, axis=1)
    normal = area / measure[:, None]
    wall = domain.tags == WALL
    mask = ~wall
    pressure = pressure.reshape(-1)
    pressure_face = pressure[faces].mean(axis=1)
    inlet = domain.tags == 1
    outlet = mask & ~inlet
    if not inlet.any() or not outlet.any() or not wall.any():
        raise ValueError("missing physical fluid patch")

    def average(m):
        return np.average(pressure_face[m], weights=measure[m])

    values = {"pressure_drop_Pa": float(average(inlet) - average(outlet))}
    for tag in np.unique(domain.tags[outlet]):
        if not is_outlet(int(tag)):
            raise ValueError("unknown fluid outlet")
        part = domain.tags == tag
        values[f"outlet_{tag}_m3_s"] = float(np.sum(area[part] * u[faces[part]].mean(axis=1)))
    return values, wall_shear(domain, xyz, u, mu, owners, normal[wall])


def wall_shear(domain, xyz, u, mu, owners, n):
    """P1 Newtonian shear resolved in each moving wall triangle's local frame."""
    faces = domain.faces[domain.tags == WALL]
    grad = _gradient(xyz, domain.cells[owners], u)
    traction = mu * np.einsum("ijk,ik->ij", grad + grad.transpose(0, 2, 1), n)
    e = xyz[faces[:, 1]] - xyz[faces[:, 0]]
    e /= np.linalg.norm(e, axis=1)[:, None]
    # Comparing vectors in a co-moving orthonormal frame avoids counting
    # rigid rotation of a material wall face as shear reversal.
    return np.column_stack(
        (np.sum(traction * e, axis=1), np.sum(traction * np.cross(n, e), axis=1), np.zeros(len(n)))
    )


def _frame_stats(p, c, volume, previous):
    _, q = _metrics(p, c)
    swept = 1.0
    if previous is not None:
        swept = float(segment_minimum(previous, p, c, volume)[0].min())
        if swept <= 0:
            raise ValueError("inverted swept cell during the measured cycle")
    return float(q.min()), swept


def _poisson_inlet(flow):
    inlet = flow.get("inlet", {})
    raw = inlet.get("flow_rate", {})
    if raw.get("profile") != "poisson":
        return None
    from .inlet_profile import settings

    keys(inlet, ("tag", "flow_rate"), ("ramp_time",))
    ramp = number(inlet.get("ramp_time", 0), "ramp_time", positive=False)
    if type(inlet["tag"]) is not int or inlet["tag"] != 1 or ramp != 0:
        raise ValueError("a nodal Poisson inlet needs fixed tag 1 with no startup ramp")
    return settings(raw)


@dataclass
class SampledPeriod:
    """One complete period, including both endpoints, in reference wall order."""

    points: np.ndarray
    triangles: np.ndarray
    area: np.ndarray
    shear: np.ndarray
    displacement: np.ndarray | None
    series: list
    fields: dict
    measurements: dict


def _cycles(directory, case, period, *, all_periods=False, trace_motion=False, startup=None):
    """Stream complete periods. Step zero is absent from EONSim output."""
    from .quality import analyze

    root = Path(directory)
    mesh = _load(root / "mesh")
    fluid, solid = split(*mesh[:5])
    profile = _poisson_inlet(case["fsi"])
    trace = None
    if profile is not None:
        from .inlet_profile import TABLE, TraceAudit, prepare

        _, table, _, view = prepare(root / "mesh", profile)
        if (root / TABLE).is_symlink() or (root / TABLE).read_bytes() != table:
            raise ValueError("nodal inlet table differs from the study mesh")
        trace = TraceAudit(fluid, view, profile)
    i, j = (interface_pairs(fluid, solid) - 1).T
    fa = analyze(fluid.points, fluid.cells, np.full(len(fluid.cells), 10))
    sa = analyze(solid.points, solid.cells, np.full(len(solid.cells), 20))
    owner = {tuple(sorted(f)): o for f, o in zip(fa.faces.tolist(), fa.owners)}
    wall = fluid.faces[fluid.tags == WALL]
    owner = np.array([owner[tuple(sorted(f))] for f in wall.tolist()])
    weights = np.linalg.norm(_area(fluid.points, wall), axis=1)
    dt = case["fsi"]["dt"]
    steps = case["fsi"]["steps"]
    count = round(period / dt)
    if count < 2 or not math.isclose(count * dt, period, rel_tol=1e-11) or steps <= count:
        raise ValueError("need both endpoints of one complete sampled period")
    with (root / "result.csv").open() as stream:
        history = list(csv.DictReader(stream))
    if len(history) != steps:
        raise ValueError("incomplete solver history")
    for k, row in enumerate(history, 1):
        if (
            int(row["step"]) != k
            or not math.isclose(float(row["time"]), k * dt, rel_tol=1.0e-10)
            or not math.isclose(float(row["accepted_dt"]), dt, rel_tol=1.0e-10)
            or not all(
                math.isfinite(float(row[key])) for key in ("residual", "stage_mass_residual")
            )
        ):
            raise ValueError("solver steps or time controls changed")
    previous_fluid = previous_solid = previous_skin = None
    series = []
    shear = []
    displacement = []
    motion_nodes = j[np.argsort(i)] if all_periods or trace_motion else None
    nodes, cells = np.unique(wall, return_inverse=True)
    triangles = cells.reshape(-1, 3)
    if all_periods and steps % count:
        raise ValueError("temporal comparison needs complete solver periods")
    start = 1 if all_periods else steps - count
    for k in range(start, steps + 1):
        flow = _field(fluid, root / f"result_step{k}.vtu", "mesh_displacement", 1.0e-10)
        body = _field(solid, root / f"result_step{k}_solid.vtu", "displacement", 1.0e-10)
        delta = flow["mesh_displacement"]
        disp = body["displacement"]
        if not np.allclose(delta[i], disp[j], rtol=0, atol=1.0e-10) or not np.allclose(
            flow["velocity"][i], body["velocity"][j], rtol=0, atol=1.0e-9
        ):
            raise ValueError("solver interface traces disagree")
        x = fluid.points + delta
        y = solid.points + disp
        fq, fj = _frame_stats(x, fluid.cells, fa.volumes, previous_fluid)
        sq, sj = _frame_stats(y, solid.cells, sa.volumes, previous_solid)
        # Use the common global trace once. When the two solvers differ
        # within their allowed interface tolerance, check both realizations.
        skin = np.empty_like(mesh[0])
        skin[solid.global_ids] = y
        skin[fluid.global_ids] = x
        if previous_skin is not None:
            check_swept(previous_skin, skin, mesh[3].faces, f"FSI steps {k - 1} to {k}")
            if not np.array_equal(previous_fluid[i], previous_solid[j]) or not np.array_equal(
                x[i], y[j]
            ):
                other = skin.copy()
                other[solid.global_ids[j]] = y[j]
                previous_skin[solid.global_ids[j]] = previous_solid[j]
                check_swept(
                    previous_skin, other, mesh[3].faces, f"solid trace steps {k - 1} to {k}"
                )
        previous_fluid, previous_solid, previous_skin = x, y, skin
        values, tau = _fluid(
            fluid, x, flow["velocity"], flow["pressure"], case["fsi"]["viscosity"], owner
        )
        if motion_nodes is not None and (not all_periods or k >= count):
            displacement.append(disp[motion_nodes])
        shear.append(tau)
        series.append(
            dict(
                step=k,
                time_s=k * dt,
                quality=min(fq, sq),
                min_swept_jacobian=min(fj, sj),
                max_wall_displacement_m=float(np.linalg.norm(disp[j], axis=1).max()),
                **values,
            )
        )
        if trace is not None:
            series[-1]["inlet"] = trace.measure(k * dt, flow)
        if startup is not None and k <= count:
            startup.append(dict(series[-1]))
        if all_periods and k < count:
            # Still audit the startup motion and boundary traces.
            series.clear()
            shear.clear()
            continue
        if len(series) == count + 1:
            fields, measurements = _summarize(series, shear, weights, values, history[:k])
            yield SampledPeriod(
                fluid.points[nodes],
                triangles,
                weights,
                np.asarray(shear),
                np.asarray(displacement) if displacement else None,
                series,
                fields,
                measurements,
            )
            shear = shear[-1:]
            displacement = displacement[-1:]
            series = [dict(series[-1], min_swept_jacobian=1.0)]
        elif len(series) == 1:
            series[0]["min_swept_jacobian"] = 1.0


def _summarize(series, shear, weights, values, history):
    count = len(series) - 1
    times = [row["time_s"] for row in series]
    data = shear_cycle(times, shear)
    valid = data["OSI_defined"]
    if not valid.any():
        raise ValueError("OSI undefined on the entire wall")
    time_weights = np.ones(len(times)) / count
    time_weights[[0, -1]] *= 0.5
    qoi = {name: float(time_weights @ [s[name] for s in series]) for name in values}
    qoi.update(
        TAWSS_Pa=float(np.average(data["TAWSS_Pa"], weights=weights)),
        OSI=float(np.average(data["OSI"][valid], weights=weights[valid])),
        wall_displacement_m=max(s["max_wall_displacement_m"] for s in series),
    )
    return data, dict(
        qoi=qoi,
        cycle_min_quality=min(s["quality"] for s in series),
        min_swept_jacobian=min(s["min_swept_jacobian"] for s in series),
        valid_osi_area_fraction=float(weights[valid].sum() / weights.sum()),
        max_stage_mass_residual=max(abs(float(s["stage_mass_residual"])) for s in history),
        max_residual=max(abs(float(s["residual"])) for s in history),
        cycle_samples=count + 1,
    )


def _archive_cycle(root, cycle, *, save):
    data, series = cycle.fields, cycle.series
    triangles = cycle.triangles
    if save:
        meshio.write_points_cells(
            root / "wall_cycle.vtu",
            cycle.points,
            [("triangle", triangles)],
            cell_data={k: [v.astype(float)] for k, v in data.items()},
        )
        _write_json(root / "cycle.json", series)
    mesh = _read(root / "wall_cycle.vtu")
    rows = load_json(root / "cycle.json")
    if (
        not isinstance(rows, list)
        or len(rows) != len(series)
        or not all(_consistent(actual, expected) for actual, expected in zip(rows, series))
        or not np.array_equal(mesh.points, cycle.points)
        or len(mesh.cells) != 1
        or mesh.cells[0].type != "triangle"
        or not np.array_equal(mesh.cells[0].data, triangles)
        or mesh.point_data
        or mesh.cell_data.keys() != data.keys()
        or any(
            len(mesh.cell_data[k]) != 1
            or mesh.cell_data[k][0].dtype.kind != "f"
            or not np.array_equal(mesh.cell_data[k][0], v.astype(float), equal_nan=True)
            for k, v in data.items()
        )
    ):
        raise ValueError("cycle or wall measurements differ from solver snapshots")


def observe(directory, case, period, *, save=True):
    cycle = next(_cycles(directory, case, period))
    _archive_cycle(Path(directory), cycle, save=save)
    return cycle.measurements


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _plan(spec):
    keys(
        spec,
        ("mesh", "case", "period_s", "families", "tolerances"),
        ("min_quality", "max_stage_mass_residual"),
    )
    keys(spec["case"], ("fsi", "solver", "time"))
    case = spec["case"]
    flow = case["fsi"]
    if (
        not isinstance(flow, dict)
        or {"body", "domains"} & flow.keys()
        or flow.get("output_interval") != 1
        or type(flow.get("steps")) is not int
    ):
        raise ValueError(
            "expected an FSI case with output on every fixed step and mesh-supplied domains"
        )
    dt = number(flow["dt"], "dt")
    period = number(spec["period_s"], "period_s")
    number(flow["viscosity"], "viscosity")
    count = round(period / dt)
    if count < 2 or not math.isclose(period, count * dt, rel_tol=1.0e-11) or flow["steps"] <= count:
        raise ValueError("need a time-aligned period and at least one preceding step")
    inlet_period = flow.get("inlet", {}).get("flow_rate", {}).get("period", period)
    if not math.isclose(number(inlet_period, "inlet period"), period):
        raise ValueError("period_s differs from the flow period")
    _poisson_inlet(flow)
    if "max_stage_mass_residual" in spec:
        number(spec["max_stage_mass_residual"], "max_stage_mass_residual")
    mesh = spec["mesh"]
    base = mesh["geometry"]
    factor = SCALES[mesh["units"]] * 1000
    case_id = dict(
        geometry=_digest(mesh),
        boundary_conditions=_digest(case),
        time_step_s=dt,
        solver_tolerance=number(case["solver"]["relative_tolerance"], "solver tolerance"),
    )
    keys(spec["families"], (), DIRECTIONS)
    if not spec["families"]:
        raise ValueError("empty study")
    plan = {}
    for axis, levels in spec["families"].items():
        if not isinstance(levels, list) or not 3 <= len(levels) <= 12:
            raise ValueError("each direction requires 3 to 12 mesh levels")
        rows = []
        for value in levels:
            number(value, "refinement parameter")
            recipe = deepcopy(mesh)
            g = recipe["geometry"]
            if base["type"] == "tube" and "algorithm" not in base:
                band = g["wall_band"]
                core = base["radial_layers"] - band["layers"]
                if axis == "tangential":
                    g["axial_size"] = value
                else:
                    if type(value) is not int:
                        raise ValueError("wall and core layer counts must be integers")
                    if axis == "core":
                        core = value
                    else:
                        band["layers"] = value
                g["radial_layers"] = core + band["layers"]
                if band.get("growth", 1) != 1 or base.get("growth", 1) != 1:
                    raise ValueError("tube study requires uniform radial spacing in each zone")
                x = [v["x"] for v in g["stations"]]
                dx = max(d / math.ceil(d / g["axial_size"]) for d in np.diff(x))
                radius = max(s["radius"] for s in g["stations"])
                spacing = (
                    float(dx),
                    radius * band["fraction"] / band["layers"],
                    radius * (1 - band["fraction"]) / core,
                )
            elif base["type"] == "surface" and base.get("backend", "tetgen") == "tetgen":
                size = g["surface_size"]
                layer = g["boundary_layer"]
                if (
                    set(size) - {"min_size", "max_size", "max_faces"}
                    or size["min_size"] != size["max_size"]
                    or not isinstance(layer["thickness"], (int, float))
                    or {"adaptive_front", "clearance_guard", "branch_repair", "feedback_guard"}
                    & layer.keys()
                    or layer.get("growth", 1) != 1
                ):
                    raise ValueError(
                        "surface study requires uniform wall sizes and fixed, uniform layers"
                    )
                if axis == "tangential":
                    size.update(min_size=value, max_size=value)
                elif axis == "normal":
                    if type(value) is not int:
                        raise ValueError("normal layer counts must be integers")
                    layer["layers"] = value
                else:
                    g["max_volume"] = value
                spacing = (
                    size["max_size"],
                    layer["thickness"] / layer["layers"],
                    g["max_volume"] ** (1 / 3),
                )
            else:
                raise ValueError("expected a wall_band tube or layered TetGen surface")
            nominal = {k: v * factor for k, v in zip(DIRECTIONS, spacing)}
            if rows and rows[-1]["spacing_mm"][axis] <= nominal[axis]:
                raise ValueError(f"{axis} spacing must strictly decrease")
            rows.append(
                dict(case=case_id, spacing_mm=nominal, recipe=recipe, run=_digest(recipe)[:16])
            )
        plan[axis] = rows
    return plan


def _solver_case(root, spec, *, write_inlet=False):
    cfg = load_json(root / "mesh" / "eonsim.json")
    if "fsi" not in cfg:
        raise ValueError("study needs fluid and solid domains")
    cfg["mesh"] = "mesh/fluid.msh"
    cfg["output"] = "result.vtu"
    cfg["fsi"]["domains"]["solid_mesh"] = "mesh/solid.msh"
    cfg["fsi"].update(spec["case"]["fsi"])
    profile = _poisson_inlet(cfg["fsi"])
    if profile is not None:
        from .inlet_profile import TABLE, prepare

        inlet, table, _, _ = prepare(root / "mesh", profile)
        cfg["fsi"]["inlet"] = inlet
        if write_inlet:
            with (root / TABLE).open("xb") as stream:
                stream.write(table)
    cfg.update(time=spec["case"]["time"], solver=spec["case"]["solver"])
    return cfg


def _solve(solver, root, spec, timeout):
    cfg = _solver_case(root, spec, write_inlet=True)
    _write_json(root / "case.json", cfg)
    for phase, options in [
        ("partition", ["-prepare", "part", "-parts", "1"]),
        ("solve", ["-partition", "part"]),
    ]:
        start = time.perf_counter()
        path = root / (phase + ".log")
        try:
            with path.open("w") as log:
                result = subprocess.run(
                    [str(solver), "-case", "case.json", *options],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=root,
                    timeout=timeout,
                    check=False,
                    env={**os.environ, "OMPI_MCA_btl": "self"},
                )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"EONSim {phase} timeout") from exc
        elapsed = time.perf_counter() - start
        text = path.read_text()
        if result.returncode or text.count("status=success") != 1:
            raise ValueError(f"EONSim {phase} failed for {root.name}: {text[-1000:]}")
    return elapsed


def _collect(root, spec, plan, runs):
    families = {}
    for axis, rows in plan.items():
        family = []
        for item in rows:
            name = item["run"]
            obs = runs[name]
            qoi = obs["measurements"]["qoi"]
            if spec["tolerances"].keys() - qoi.keys():
                raise ValueError("unknown requested study quantity")
            if obs["measurements"]["max_stage_mass_residual"] > spec.get(
                "max_stage_mass_residual", np.inf
            ):
                raise ValueError("mass residual above study limit")
            family.append(
                dict(
                    case=item["case"],
                    spacing_mm=item["spacing_mm"],
                    cells=obs["cells"],
                    solve_seconds=obs["solve_seconds"],
                    qoi={k: qoi[k] for k in spec["tolerances"]},
                    cycle_min_quality=obs["measurements"]["cycle_min_quality"],
                )
            )
        families[axis] = family
    measures = dict(
        families=families, tolerances=spec["tolerances"], min_quality=spec.get("min_quality", 0.0)
    )
    return measures, compare(measures)


def _files(root):
    names = [
        "case.json",
        "recipe.json",
        "mesh/manifest.json",
        "result.csv",
        "cycle.json",
        "wall_cycle.vtu",
        "solve.log",
        "partition.log",
    ]
    names.extend(p.name for p in sorted(root.glob("result_step*.vtu")))
    if (root / "inlet.dat").is_file():
        names.append("inlet.dat")
    return {k: _hash(root / k) for k in names}


def _extension(root, spec, plan, identity):
    """Only append finer levels or new families under the same experimental controls."""
    previous = load_json(root / "prior-settings.json")
    receipt = load_json(root / "prior-runs.json")
    old_plan = _plan(previous)
    if (
        dict(previous, families=spec["families"]) != spec
        or receipt["solver_sha256"] != identity
        or receipt["plan"] != old_plan
        or any(plan.get(k, [])[: len(rows)] != rows for k, rows in old_plan.items())
    ):
        raise ValueError("extension changed controls, geometry, solver or an existing study level")
    used = {item["run"] for rows in old_plan.values() for item in rows}
    if used != receipt["runs"].keys():
        raise ValueError("inconsistent prior study")
    return receipt["runs"], dict(
        settings_sha256=_hash(root / "prior-settings.json"),
        runs_sha256=_hash(root / "prior-runs.json"),
        reused=sorted(used),
    )


def _reuse(folder, dest, run):
    """Copy only the audited solver files after rebuilding the same mesh locally."""
    for name, digest in run["sha256"].items():
        if name not in ("recipe.json", "mesh/manifest.json"):
            if Path(name).name != name or name in (".", "..") or (folder / name).is_symlink():
                raise ValueError("unexpected study file")
            shutil.copyfile(folder / name, dest / name)
        if _hash(dest / name) != digest:
            raise ValueError("reconstructed mesh or solver output differs from prior study")


def run(path, out, solver, *, timeout=300.0, extend_from=None):
    spec = load_json(path)
    if spec["mesh"]["geometry"]["type"] == "surface":
        g = spec["mesh"]["geometry"]
        g["path"] = str((Path(path).resolve().parent / g["path"]).resolve(strict=True))
    plan = _plan(spec)
    timeout = number(timeout, "timeout")
    exe = Path(solver).resolve(strict=True)
    identity = _hash(exe)
    runs = {}
    prior = {}
    receipt = dict(solver_sha256=identity, runs=runs, plan=plan)
    with staging(out) as stage:
        if extend_from is not None:
            previous = Path(extend_from)
            before = [_hash(previous / name) for name in ("settings.json", "runs.json")]
            verify(previous)
            for name, digest in zip(("settings.json", "runs.json"), before):
                dest = stage / ("prior-" + name)
                shutil.copyfile(previous / name, dest)
                if _hash(dest) != digest:
                    raise ValueError("prior study changed during verification")
            prior, receipt["extension"] = _extension(stage, spec, plan, identity)
        _write_json(stage / "settings.json", spec)
        for rows in plan.values():
            for item in rows:
                key = item["run"]
                if key in runs:
                    continue
                root = stage / key
                root.mkdir()
                _write_json(root / "recipe.json", item["recipe"])
                info = build(root / "recipe.json", root / "mesh")
                if key in prior:
                    _reuse(previous / key, root, prior[key])
                    elapsed = prior[key]["solve_seconds"]
                else:
                    elapsed = _solve(exe, root, spec, timeout)
                obs = observe(root, spec["case"], spec["period_s"], save=key not in prior)
                runs[key] = dict(
                    solve_seconds=elapsed,
                    cells=info["tetrahedra"],
                    measurements=obs,
                    sha256=_files(root),
                )
                if key in prior and not _consistent(runs[key], prior[key]):
                    raise ValueError("prior observations changed during extension")
        measured, result = _collect(stage, spec, plan, runs)
        if _hash(exe) != identity:
            raise ValueError("solver changed during study")
        _write_json(stage / "runs.json", receipt)
        _write_json(stage / "observations.json", measured)
        _write_json(stage / "comparison.json", result)
    return result


def verify(directory):
    root = Path(directory)
    spec = load_json(root / "settings.json")
    plan = _plan(spec)
    receipt = load_json(root / "runs.json")
    keys(receipt, ("solver_sha256", "runs", "plan"), ("extension",))
    runs = receipt["runs"]
    expected = {item["run"]: item["recipe"] for rows in plan.values() for item in rows}
    if plan != receipt["plan"] or runs.keys() != expected.keys():
        raise ValueError("study plan differs")
    if "extension" in receipt or any(root.glob("prior-*.json")):
        prior, evidence = _extension(root, spec, plan, receipt["solver_sha256"])
        if receipt.get("extension") != evidence or any(
            not _consistent(runs[k], old) for k, old in prior.items()
        ):
            raise ValueError("extended study differs from its prior evidence")
    for name, recipe in expected.items():
        folder = root / name
        run = runs[name]
        if (
            run["sha256"] != _files(folder)
            or load_json(folder / "recipe.json") != recipe
            or load_json(folder / "case.json") != _solver_case(folder, spec)
            or run["cells"] != len(_load(folder / "mesh")[1])
        ):
            raise ValueError("study case or output changed")
        obs = observe(folder, spec["case"], spec["period_s"], save=False)
        if not _consistent(obs, run["measurements"]):
            raise ValueError("study measurements differ from solver fields")
    measured, result = _collect(root, spec, plan, runs)
    if not _consistent(measured, load_json(root / "observations.json")) or not _consistent(
        result, load_json(root / "comparison.json")
    ):
        raise ValueError("study comparison differs")
    return result
