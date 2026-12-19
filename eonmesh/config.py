"""Strict input validation. Geometry files are resolved against the recipe file."""

import json
import math
from pathlib import Path

import numpy as np

SCALES = {"m": 1.0, "cm": 0.01, "mm": 0.001, "um": 1e-6}
FLUID, SOLID = 10, 20
WALL, INTERFACE, EXTERIOR = 3, 13, 14


def _unique(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate key in JSON")
    return obj


def load_json(path):
    def reject(literal):
        raise ValueError(f"invalid JSON number: {literal}")

    return json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique, parse_constant=reject
    )


def keys(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    missing = set(required) - obj.keys()
    unknown = obj.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")


def number(x, name, *, positive=True):
    try:
        valid = type(x) in (float, int) and math.isfinite(x) and (not positive or x > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}number")
    return float(x)


def vector(x, name):
    if not isinstance(x, list) or len(x) != 3:
        raise ValueError(f"{name} requires three coordinates")
    return np.array([number(v, name, positive=False) for v in x])


def is_outlet(tag):
    return tag == 2 or 100 <= tag <= 2_147_483_647


def recipe(path):
    cfg = load_json(path)
    keys(cfg, ("version", "units", "geometry"), ("quality", "centerline", "adapt", "meshopt", "repair", "spr", "layer_opt"))
    if type(cfg["version"]) is not int or cfg["version"] != 1:
        raise ValueError("version must be 1")
    if not isinstance(cfg["units"], str) or cfg["units"] not in SCALES:
        raise ValueError("units must be m, cm, mm or um")
    geometry = cfg["geometry"]
    if not isinstance(geometry, dict) or geometry.get("type") not in (
        "tube",
        "surface",
        "cad",
        "hybrid",
        "dissection",
        "labelled_tet",
        "tet_mesh",
    ):
        raise ValueError("geometry.type must be tube, surface, cad, hybrid, dissection, labelled_tet or tet_mesh")
    if geometry["type"] == "cad":
        from . import cad_plan

        cad_plan.validate(geometry)
        if cad_plan.enabled(geometry) and ("adapt" in cfg or "meshopt" in cfg):
            raise ValueError("CAD planning requires fixed topology. Use repair for local optimization")
    if geometry["type"] == "cad" and "boundary_layer" in geometry:
        from .cad_layers import settings

        settings(geometry)
        if "adapt" in cfg or "meshopt" in cfg:
            raise ValueError("CAD layers require fixed topology. Use repair for local optimization")
    if geometry["type"] == "tube" and "algorithm" in geometry:
        if "adapt" in cfg or "meshopt" in cfg:
            raise ValueError("direct tube layer boundaries require fixed topology. Use repair for local optimization")
    if "surface_slip" in geometry:
        from .cad_slip import settings

        direct_tube = geometry["type"] == "tube" and "algorithm" in geometry
        if (geometry["type"] != "cad" and not direct_tube) or any(k in cfg for k in ("adapt", "meshopt")):
            raise ValueError("surface_slip requires CAD or a direct tube without subsequent MMG/PDE")
        settings(geometry["surface_slip"])
    source = None
    if "adapt" in cfg and isinstance(cfg["adapt"], dict) and "metric_gradation" in cfg["adapt"]:
        from .mmg_metric_input import settings as metric_input_settings

        metric_input_settings(cfg["adapt"])
    if "adapt" in cfg and isinstance(cfg["adapt"], dict) and cfg["adapt"].get("domain") == "fluid":
        if cfg["adapt"].get("preserve_surface", True) is not True or "quality_guard" not in cfg["adapt"]:
            raise ValueError("fluid-only adaptation requires preserve_surface=true and quality_guard")
    if "layer_opt" in cfg:
        from . import layer_opt

        layer_opt.settings(cfg)
    if "spr" in cfg:
        from .spr_audit import validate

        validate(cfg)
    if "repair" in cfg:
        from .repair import settings

        settings(cfg["repair"])
        if ("adapt" in cfg or "meshopt" in cfg or geometry["type"] == "hybrid"
                or ("boundary_layer" in geometry and geometry["type"] not in ("tube", "cad"))):
            raise ValueError("repair requires fixed Tet4 topology, without MMG/PDE/prism stages")
    if geometry["type"] == "surface" and "boundary_layer" in geometry and ("adapt" in cfg or "meshopt" in cfg):
        raise ValueError("fluid prism layers cannot be combined with adaptation or PDE optimization")
    if geometry["type"] == "hybrid" and ("adapt" in cfg or "centerline" in cfg or "meshopt" in cfg):
        raise ValueError("hybrid meshes cannot use tetrahedral adaptation or centerlines")
    if "meshopt" in cfg:
        from .pdeopt import settings

        settings(cfg["meshopt"])
        if geometry["type"] in ("dissection", "labelled_tet"):
            raise ValueError("meshopt protocol 1 does not lock internal dissection anatomy interfaces")
    if geometry["type"] in ("dissection", "labelled_tet") and "adapt" in cfg:
        raise ValueError("MMG3D adaptation does not transport dissection anatomy IDs")
    if geometry["type"] == "labelled_tet" and "centerline" in cfg:
        raise ValueError("labelled_tet import does not rebuild anatomical centerlines")
    if geometry["type"] in ("surface", "cad", "labelled_tet", "tet_mesh"):
        if not isinstance(geometry.get("path"), str) or not geometry["path"]:
            raise ValueError("geometry.path must name a file")
        source = (Path(path).resolve().parent / geometry["path"]).resolve(strict=True)
        if not source.is_file():
            raise ValueError("geometry.path must name a file")
    quality = cfg.get("quality", {})
    keys(quality, (), ("min_mean_ratio",))
    threshold = number(quality.get("min_mean_ratio", 0), "min_mean_ratio", positive=False)
    if not 0 <= threshold <= 1:
        raise ValueError("min_mean_ratio must be in [0, 1]")
    return cfg, source, SCALES[cfg["units"]], threshold
