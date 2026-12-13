"""Optional EONSim meshopt backend; independent geometry and identity acceptance."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from .config import keys, load_json, number
from .domains import split
from .quality import analyze

PROTOCOL = "eonsim-meshopt protocol 1"
METHODS = ("laplace", "weighted-laplace", "metric-graph", "linear-elasticity",
           "hyperelastic", "winslow", "mmpde", "tmop-tet4")
STATUSES = ("iteration_limit", "all_nodes_fixed", "stationary", "quality_stalled",
            "stationary_solution", "damped_solution")


def settings(cfg):
    keys(cfg, ("method",), ("iterations", "weight_power", "metric", "poisson",
                            "min_relative_volume", "timeout", "matrix_free"))
    if not isinstance(cfg["method"], str) or cfg["method"] not in METHODS:
        raise ValueError("unsupported meshopt method")
    result = {"method": cfg["method"]}
    for name, default, upper in (("iterations", 20, 10000), ("timeout", 240, 420)):
        value = cfg.get(name, default)
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError(f"meshopt {name} must be an integer in [1,{upper}]")
        result[name] = value
    for name, default, upper in (("weight_power", .5, 2), ("poisson", .25, .49)):
        value = number(cfg.get(name, default), name, positive=False)
        if value < 0 or value > upper or (name == "poisson" and value == upper):
            raise ValueError(f"invalid meshopt {name}")
        result[name] = value
    value = number(cfg.get("min_relative_volume", 1e-6), "min_relative_volume")
    if value > 1:
        raise ValueError("min_relative_volume must not exceed 1")
    result["min_relative_volume"] = value
    metric = cfg.get("metric", [1, 1, 1])
    if not isinstance(metric, list) or len(metric) != 3:
        raise ValueError("meshopt metric requires three positive diagonal coefficients")
    result["metric"] = [number(v, "metric") for v in metric]
    if "metric" in cfg and cfg["method"] not in ("metric-graph", "mmpde", "tmop-tet4"):
        raise ValueError("diagonal metric requires metric-graph, mmpde or tmop-tet4")
    matrix_free = cfg.get("matrix_free", False)
    if type(matrix_free) is not bool or (matrix_free and cfg["method"] not in ("hyperelastic", "tmop-tet4")):
        raise ValueError("matrix_free requires hyperelastic or tmop-tet4 and a boolean value")
    result["matrix_free"] = matrix_free
    return result


def _invoke(command, timeout):
    try:
        run = subprocess.run(command, shell=False, capture_output=True, text=True,
                             errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("EONSim meshopt timed out") from exc
    if run.returncode:
        raise ValueError(f"EONSim meshopt failed ({run.returncode}): "
                         f"{(run.stderr or run.stdout)[-1200:]}")
    return run.stdout.strip()


def _backend():
    # Only the trusted local environment may select an executable. A recipe
    # (including an uploaded GUI recipe) cannot choose paths or PETSc options.
    executable = shutil.which(os.environ.get("EONSIM_MESHOPT", "eonsim-meshopt"))
    if executable is None:
        raise ValueError("EONSim meshopt not found; install eonsim-meshopt or set EONSIM_MESHOPT")
    path = Path(executable).resolve(strict=True)
    version = _invoke([str(path), "--version"], 15)
    if version != PROTOCOL:
        raise ValueError(f"incompatible EONSim meshopt protocol: {version}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return path, digest.hexdigest()


def _quality(analysis):
    return {"minimum": analysis.report["mean_ratio"]["min"],
            "mean": analysis.report["mean_ratio"]["mean"],
            "min_volume": analysis.report["volume"]["min"],
            "volume": analysis.report["volume"]["sum"]}


def _compare_report(record, before, after, method):
    if not isinstance(record, dict) or record.get("protocol") != 1 or record.get("method") != method or record.get("status") not in STATUSES:
        raise ValueError("invalid EONSim meshopt receipt")
    for name in ("accepted_steps", "rejected_steps", "linear_iterations", "nonlinear_iterations"):
        if type(record.get(name)) is not int or record[name] < 0:
            raise ValueError("invalid meshopt iteration count")
    for name, a in (("before", before), ("after", after)):
        q = _quality(a)
        keys(record.get(name), q.keys())
        for field, expected in q.items():
            actual = number(record[name][field], field, positive=False)
            if not np.isclose(actual, expected, rtol=2e-12, atol=0):
                raise ValueError(f"meshopt receipt {name}.{field} disagrees with independent geometry")


def verify_geometry(old, new, cells, regions, cfg, threshold):
    before = analyze(old, cells, regions)
    after = analyze(new, cells, regions, min_mean_ratio=threshold)
    locked = np.unique(before.faces)
    if not np.array_equal(old[locked], new[locked]):
        raise ValueError("meshopt moved exterior or interface vertices")
    if np.any(after.volumes < cfg["min_relative_volume"] * before.volumes):
        raise ValueError("meshopt relative cell volume below limit")
    for tag, p in before.report["regions"].items():
        q = after.report["regions"][tag]
        if (q["mean_ratio"]["min"] + 1e-12 < p["mean_ratio"]["min"]
                or q["mean_ratio"]["mean"] + 1e-12 < p["mean_ratio"]["mean"]
                or abs(q["volume"]["sum"] / p["volume"]["sum"] - 1) > 2e-10):
            raise ValueError("meshopt degraded regional quality or volume")
    return before, after


def optimize(points, cells, regions, analysis, tags, cfg, threshold):
    from .bundle import _read, _write_msh

    cfg = settings(cfg)
    executable, digest = _backend()
    domains = split(points, cells, regions, analysis, tags)
    candidate = points.copy()
    receipts = {}
    # Optimize each split domain separately. All interface vertices are
    # exactly locked, and global vertex identities map the results back.
    with TemporaryDirectory(prefix="eonmesh-pde-") as folder:
        root = Path(folder)
        for domain in domains:
            src = root / (domain.name + "-in.msh")
            out = root / (domain.name + "-out.msh")
            report = root / (domain.name + ".json")
            _write_msh(src, domain)
            cmd = [str(executable), "--input", str(src), "--output", str(out),
                   "--report", str(report), "--method", cfg["method"],
                   "--iterations", str(cfg["iterations"]), "--min-ratio", str(threshold),
                   "--min-relative-volume", str(cfg["min_relative_volume"]),
                   "--weight-power", str(cfg["weight_power"]), "--poisson", str(cfg["poisson"]),
                   "--matrix-free", str(int(cfg["matrix_free"]))]
            for axis, v in zip("xyz", cfg["metric"]):
                cmd += ["--metric-" + axis, str(v)]
            _invoke(cmd, cfg["timeout"])
            m = _read(out)
            if ([b.type for b in m.cells] != ["triangle", "tetra"]
                    or m.points.shape != domain.points.shape
                    or not np.array_equal(m.cells[0].data, domain.faces)
                    or not np.array_equal(m.cells[1].data, domain.cells)):
                raise ValueError("meshopt changed topology or numbering")
            for name in ("gmsh:physical", "gmsh:geometrical"):
                if (name not in m.cell_data
                        or not np.array_equal(m.cell_data[name][0], domain.tags)
                        or not np.all(m.cell_data[name][1] == domain.region)):
                    raise ValueError("meshopt changed boundary or region labels")
            region = np.full(len(domain.cells), domain.region)
            before, after = verify_geometry(domain.points, m.points, domain.cells, region,
                                            cfg, threshold)
            record = load_json(report)
            _compare_report(record, before, after, cfg["method"])
            receipts[domain.name] = record
            candidate[domain.global_ids] = m.points
    before, after = verify_geometry(points, candidate, cells, regions, cfg, threshold)
    return candidate, after, {"protocol": 1, "backend_sha256": digest,
                              "settings": cfg, "before": before.report,
                              "after": after.report, "domains": receipts}


def verify_bundle(directory, points, cells, regions, cfg, threshold, tags):
    from .bundle import _consistent, _read

    cfg = settings(cfg)
    old = _read(directory / "meshopt_before.vtu")
    if ([b.type for b in old.cells] != ["tetra"]
            or not np.array_equal(old.cells[0].data, cells)
            or not np.array_equal(old.cell_data["RegionID"][0], regions)):
        raise ValueError("meshopt before/after connectivity mismatch")
    before, after = verify_geometry(old.points, points, cells, regions, cfg, threshold)
    audit = load_json(directory / "meshopt.json")
    if not isinstance(audit, dict):
        raise ValueError("invalid meshopt audit")
    digest = audit.get("backend_sha256", "")
    if (audit.get("protocol") != 1 or audit.get("settings") != cfg
            or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            or not _consistent(audit["before"], before.report)
            or not _consistent(audit["after"], after.report)):
        raise ValueError("meshopt audit does not match independent geometry")
    lhs = split(old.points, cells, regions, before, tags)
    rhs = split(points, cells, regions, after, tags)
    if set(audit["domains"]) != {d.name for d in lhs}:
        raise ValueError("meshopt receipt domain mismatch")
    for d0, d1 in zip(lhs, rhs):
        region = np.full(len(d0.cells), d0.region)
        q0, q1 = verify_geometry(d0.points, d1.points, d0.cells, region, cfg, threshold)
        _compare_report(audit["domains"][d0.name], q0, q1, cfg["method"])
    return before.report
