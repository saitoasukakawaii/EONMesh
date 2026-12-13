"""Reproducible local recipe batches and geometry-preserving surface mesher sweeps."""
import copy
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .bundle import build, check, _hash, _write_json
from .config import keys, load_json, number, recipe
from .topology import audit_bundle


def _variant(cfg, overrides):
    result = copy.deepcopy(cfg)
    if not overrides:
        return result
    keys(overrides, (), ("backend", "max_volume", "min_ratio", "size", "wall_smoothing_iterations", "wall_normal_weighting", "wall_normal_source", "surface_size"))
    g = result["geometry"]
    if g["type"] != "surface":
        raise ValueError("meshing overrides require surface geometry")
    backend = overrides.get("backend", g.get("backend", "tetgen"))
    if backend not in ("tetgen", "netgen"):
        raise ValueError("invalid surface meshing backend")
    g["backend"] = backend
    allowed = {"max_volume", "min_ratio"} if backend == "tetgen" else {"size"}
    if set(overrides) - allowed - {"backend", "wall_smoothing_iterations", "wall_normal_weighting", "wall_normal_source", "surface_size"}:
        raise ValueError("meshing overrides do not match backend")
    for name in {"max_volume", "min_ratio", "size"} - allowed:
        g.pop(name, None)
    for name in allowed & overrides.keys():
        g[name] = number(overrides[name], name)
    if ("max_volume" if backend == "tetgen" else "size") not in g:
        raise ValueError("switching backend requires its sizing parameter")
    if "wall_smoothing_iterations" in overrides:
        if "wall" not in g:
            raise ValueError("wall smoothing requires wall extrusion")
        n = overrides["wall_smoothing_iterations"]
        if type(n) is not int or not 0 <= n <= 100:
            raise ValueError("invalid wall smoothing iteration count")
        g["wall"]["smoothing_iterations"] = n
    if "wall_normal_weighting" in overrides:
        if "wall" not in g or overrides["wall_normal_weighting"] not in ("area", "angle"):
            raise ValueError("wall_normal_weighting requires a wall and area or angle")
        g["wall"]["normal_weighting"] = overrides["wall_normal_weighting"]
    if "wall_normal_source" in overrides:
        if "wall" not in g or overrides["wall_normal_source"] not in ("mesher", "reference"):
            raise ValueError("wall_normal_source requires a wall and mesher or reference")
        g["wall"]["normal_source"] = overrides["wall_normal_source"]
    if "surface_size" in overrides:
        from .surface_size import settings

        settings(overrides["surface_size"])
        g["surface_size"] = copy.deepcopy(overrides["surface_size"])
    return result


def _comparison(report, reference, volume_tol, area_tol):
    reasons = []
    if set(report["regions"]) != set(reference["regions"]):
        reasons.append("region set differs")
    else:
        for tag, old in reference["regions"].items():
            new = report["regions"][tag]
            if abs(new["volume"]["sum"] / old["volume"]["sum"] - 1) > volume_tol + 1e-12:
                reasons.append(f"region {tag} volume differs")
    if set(report["patches"]) != set(reference["patches"]):
        reasons.append("patch set differs")
    else:
        for tag, old in reference["patches"].items():
            new = report["patches"][tag]
            if (old["domain"] != new["domain"] or
                    abs(new["area_m2"] / old["area_m2"] - 1) > area_tol + 1e-12):
                reasons.append(f"patch {tag} area or domain differs")
    return reasons


def run_batch(spec_path, destination, *, cache_dir=None):
    spec_path = Path(spec_path).resolve(strict=True)
    spec = load_json(spec_path)
    keys(spec, ("version", "cases"), ("reference", "max_volume_change", "max_patch_area_change",
                                     "strict_topology", "pareto"))
    if type(spec["version"]) is not int or spec["version"] != 1:
        raise ValueError("batch version must be 1")
    strict = spec.get("strict_topology", True)
    if type(strict) is not bool:
        raise ValueError("strict_topology must be boolean")
    cases = spec["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 100:
        raise ValueError("batch needs 1 to 100 cases")
    volume_tol = number(spec.get("max_volume_change", .01), "max_volume_change", positive=False)
    area_tol = number(spec.get("max_patch_area_change", .02), "max_patch_area_change", positive=False)
    if not 0 <= volume_tol < 1 or not 0 <= area_tol < 1:
        raise ValueError("comparison tolerances must be in [0,1)")
    if "pareto" in spec:
        from .pareto import settings

        settings(spec["pareto"])
        if "reference" not in spec or not strict:
            raise ValueError("Pareto comparison requires reference and strict_topology=true")
    names, recipes, planned = set(), set(), []
    for case in cases:
        keys(case, ("name", "recipe"), ("meshing", "repair", "adapt"))
        name = case["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
            raise ValueError("unsafe batch case name")
        if name.lower() == "recipes" or name.lower() in names:
            raise ValueError("duplicate batch case name")
        names.add(name.lower())
        if not isinstance(case["recipe"], str):
            raise ValueError("batch recipe must be a path")
        path = (spec_path.parent / case["recipe"]).resolve(strict=True)
        cfg, source, _, _ = recipe(path)
        cfg = _variant(cfg, case.get("meshing", {}))
        if "adapt" in case:
            if case["adapt"] is None:
                cfg.pop("adapt", None)
            elif isinstance(case["adapt"], dict):
                cfg["adapt"] = copy.deepcopy(case["adapt"])
            else:
                raise ValueError("batch adapt must be an object or null")
        if "repair" in case:
            from .repair import settings

            cfg["repair"] = settings(case["repair"])
            if "adapt" in cfg or "meshopt" in cfg or cfg["geometry"]["type"] == "hybrid" or "boundary_layer" in cfg["geometry"]:
                raise ValueError("batch repair requires fixed Tet4 topology")
        if source is not None:
            cfg["geometry"]["path"] = str(source)
        recipes.add(path)
        planned.append((name, cfg, source, _hash(source) if source else None))
    reference = spec.get("reference")
    if reference is not None:
        if not isinstance(reference, str) or reference not in {name for name, *_ in planned}:
            raise ValueError("reference must name a batch case")
        if len(recipes) != 1:
            raise ValueError("ranked sweeps require one common geometry recipe")
        if any(cfg["geometry"]["type"] == "hybrid" for _, cfg, *_ in planned):
            raise ValueError("ranked sweeps require Tet4 bundles, not hybrid companions")
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cache = runtime = None
    if cache_dir is not None:
        from . import cache as cache_module

        cache = Path(cache_dir).resolve()
        target = destination.resolve()
        if cache == target or cache in target.parents or target in cache.parents:
            raise ValueError("cache and batch output must be separate directories")
        cache.mkdir(parents=True, exist_ok=True)
        runtime = cache_module.runtime_identity()
    with TemporaryDirectory(dir=destination.parent, prefix=".eonmesh-batch-") as tmp:
        stage = Path(tmp) / "batch"
        stage.mkdir()
        (stage / "recipes").mkdir()
        results, reports = {}, {}
        for name, cfg, source, digest in planned:
            input_path = stage / "recipes" / (name + ".json")
            _write_json(input_path, cfg)
            out = stage / name
            cache_key, cache_identity, reused = None, None, False
            try:
                if source and _hash(source) != digest:
                    raise ValueError("geometry changed after batch planning")
                report = None
                if cache is not None:
                    cache_key, cache_identity = cache_module.case_identity(cfg, digest, runtime)
                    report = cache_module.restore(cache, cache_key, cache_identity, out)
                    reused = report is not None
                if report is None:
                    report = build(input_path, out)
                if source and _hash(source) != digest:
                    raise ValueError("geometry changed during batch")
                if check(out) != report:
                    raise ValueError("bundle recheck differs")
                topology = audit_bundle(out / "tet4" if (out / "hybrid.json").exists() else out)
                if strict and not topology["strict_pass"]:
                    raise ValueError("strict topology audit failed")
                if cache is not None and not reused:
                    if cache_module.case_identity(cfg, digest, cache_module.runtime_identity())[0] != cache_key:
                        raise ValueError("execution identity changed during mesh generation")
                    cache_module.store(cache, cache_key, cache_identity, out)
                reports[name] = report
                results[name] = {"status": "passed", "quality": report["mean_ratio"],
                                 "tetrahedra": report["tetrahedra"],
                                 "topology_pass": topology["strict_pass"],
                                 "source_sha256": digest}
            except (ValueError, RuntimeError, OSError, ImportError, KeyError, OverflowError) as exc:
                results[name] = {"status": "failed", "error": str(exc), "source_sha256": digest}
            if cache is not None:
                results[name]["cache"] = {"key": cache_key, "reused": reused}
        ranking = []
        if reference is not None:
            if reference in reports:
                for name, report in reports.items():
                    failures = _comparison(report, reports[reference], volume_tol, area_tol)
                    results[name]["comparison_failures"] = failures
                    if not failures:
                        ranking.append(name)
                ranking.sort(key=lambda n: (-reports[n]["mean_ratio"]["min"],
                                            -reports[n]["mean_ratio"]["p05"],
                                            -reports[n]["mean_ratio"]["mean"],
                                            reports[n]["tetrahedra"], n))
            else:
                for name in reports:
                    results[name]["comparison_failures"] = ["reference failed"]
        receipt = {"format": 1, "reference": reference, "strict_topology": strict,
                   "max_volume_change": volume_tol, "max_patch_area_change": area_tol,
                   "cases": results, "ranking": ranking,
                   "all_passed": all(x["status"] == "passed" and not x.get("comparison_failures")
                                     for x in results.values())}
        if "pareto" in spec:
            from .pareto import select

            receipt["pareto"] = select(reports, ranking, spec["pareto"])
            receipt["all_passed"] &= bool(receipt["pareto"]["front"])
        _write_json(stage / "batch.json", receipt)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    return receipt
