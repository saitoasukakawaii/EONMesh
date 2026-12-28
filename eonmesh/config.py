"""Recipe validation and geometry path resolution. Retain the public validation helpers."""
from pathlib import Path

from .schema import EXTERIOR as EXTERIOR
from .schema import FLUID as FLUID
from .schema import INTERFACE as INTERFACE
from .schema import (
    SCALES,
    keys,
    load_json,
    number,
)
from .schema import SOLID as SOLID
from .schema import WALL as WALL
from .schema import is_outlet as is_outlet
from .schema import vector as vector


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
                or ("boundary_layer" in geometry and geometry["type"] not in ("tube", "cad", "surface"))):
            raise ValueError("repair requires fixed Tet4 topology, without MMG/PDE or hybrid stages")
    if geometry["type"] in ("surface","tet_mesh") and "boundary_layer" in geometry and ("adapt" in cfg or "meshopt" in cfg):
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
