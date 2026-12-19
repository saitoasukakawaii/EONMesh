"""Opt-in quality acceptance and reproducible rollback for MMG3D."""
import meshio
import numpy as np

from .schema import keys, number
from .domains import split
from .quality import analyze

FILES = ("adaptation_before.vtu", "adaptation_candidate.vtu")
METRICS = {"min": "max_min_drop", "p05": "max_p05_drop", "mean": "max_mean_drop"}


def settings(value):
    keys(value, (), ("on_degradation", *METRICS.values()))
    mode = value.get("on_degradation", "reject")
    if mode not in ("reject", "rollback"):
        raise ValueError("quality_guard.on_degradation must be reject or rollback")
    result = {"on_degradation": mode}
    for name in METRICS.values():
        n = number(value.get(name, 0), name, positive=False)
        if not 0 <= n <= 1:
            raise ValueError(f"{name} must be in [0,1]")
        result[name] = n
    return result


def violations(before, after, policy):
    if set(before["regions"]) != set(after["regions"]):
        raise ValueError("adaptation changed regions")
    failures = []
    for region in sorted(before["regions"]):
        old = before["regions"][region]["mean_ratio"]
        new = after["regions"][region]["mean_ratio"]
        for metric, key in METRICS.items():
            if old[metric] - new[metric] > policy[key] + 1e-12:
                failures.append(f"region {region}: {metric} mean ratio degraded")
    return failures


def snapshot(path, state, *, anatomy=None):
    points, cells, regions, analysis, tags = state
    fields = {"BoundaryID": [tags, np.zeros(len(cells), dtype=np.int64)],
              "RegionID": [np.zeros(len(tags), dtype=np.int64), regions]}
    if anatomy is not None:
        fields["AnatomyID"] = [np.zeros(len(tags), dtype=np.int64), anatomy]
    meshio.write_points_cells(path, points, [("triangle", analysis.faces), ("tetra", cells)],
                             cell_data=fields)


def read_snapshot(path):
    from .bundle_io import _read

    m = _read(path)
    if [b.type for b in m.cells] != ["triangle", "tetra"]:
        raise ValueError("invalid adaptation snapshot cell types")
    cells = m.cells[1].data
    regions = m.cell_data["RegionID"][1]
    tags = m.cell_data["BoundaryID"][0]
    a = analyze(m.points, cells, regions)
    if not np.array_equal(a.faces, m.cells[0].data):
        raise ValueError("adaptation snapshot faces disagree with cells")
    split(m.points, cells, regions, a, tags)
    return m.points, cells, regions, a, tags


def apply(directory, before, candidate, audit, config):
    policy = settings(config["quality_guard"])
    failures = violations(before[3].report, candidate[3].report, policy)
    if failures and policy["on_degradation"] == "reject":
        raise ValueError("MMG3D quality guard: " + "; ".join(failures))
    decision = "rollback" if failures else "accepted"
    snapshot(directory / FILES[0], before)
    snapshot(directory / FILES[1], candidate)
    audit["quality_guard"] = {"settings": policy, "decision": decision, "violations": failures}
    selected = before if failures else candidate
    if failures:
        audit["after"] = before[3].report
        audit["relative_volume_change"] = {key: 0.0 for key in before[3].report["regions"]}
    return selected


def verify(directory, audit, config, selected, scale):
    from .adapt import _check_surfaces
    from .bundle_io import _consistent

    before, candidate = [read_snapshot(directory / f) for f in FILES]
    domain = config.get("domain","all")
    if domain not in ("all","fluid") or audit.get("domain","all") != domain:
        raise ValueError("adaptation domain receipt mismatch")
    if domain == "fluid":
        from .adapt_domain import verify_solid

        if config.get("preserve_surface",True) is not True:
            raise ValueError("fluid-only adaptation requires a fixed surface")
        verify_solid(before,candidate)
    policy = settings(config["quality_guard"])
    failures = violations(before[3].report, candidate[3].report, policy)
    if failures and policy["on_degradation"] == "reject":
        raise ValueError("rejected adaptation was published")
    expected = {"settings": policy, "decision": "rollback" if failures else "accepted",
                "violations": failures}
    if audit.get("quality_guard") != expected or not _consistent(audit["before"], before[3].report):
        raise ValueError("inconsistent adaptation quality guard")
    if set(before[4]) != set(candidate[4]):
        raise ValueError("adaptation candidate changed labels")
    limit = config.get("max_volume_change", 0.01)
    for region, old in before[3].report["regions"].items():
        new = candidate[3].report["regions"][region]
        if abs(new["volume"]["sum"] / old["volume"]["sum"] - 1) > limit + 1e-12:
            raise ValueError("adaptation candidate volume drift")
    if config.get("preserve_surface", True):
        tolerance = max(float(np.max(np.abs(before[0]))), scale) * 1e-12
        _check_surfaces((before[0], before[3].faces, before[4]),
                        (candidate[0], candidate[3].faces, candidate[4]), tolerance)
    choice = before if failures else candidate
    if not all(np.array_equal(choice[i], selected[i]) for i in (0, 1, 2, 4)):
        raise ValueError("adaptation selected geometry disagrees with quality guard")
