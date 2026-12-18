"""Verify a reconstruction export without invoking CAD or surface reconstruction."""

import hashlib
import math
from pathlib import Path

from .config import load_json


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(directory, source=None):
    root = Path(directory)
    report = load_json(root / "reverse.json")
    if not isinstance(report, dict) or not isinstance(report.get("sha256"), dict):
        raise ValueError("invalid reverse report")
    if source is not None and digest(source) != report["source_sha256"]:
        raise ValueError("source STL checksum mismatch")
    required = {
        "fsi.step",
        "fluid.step",
        "wall.step",
        "fluid.stl",
        "wall.stl",
        "shared.brep",
        "recipe.json",
        "cad.json",
    }
    files = report["sha256"]
    if "mesh" in report:
        required.update({"mesh/manifest.json", "topology.json"})
    if not required.issubset(files):
        raise ValueError("incomplete reverse manifest")
    for name, expected in files.items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root.resolve())
            or not path.is_file()
            or digest(path) != expected
        ):
            raise ValueError(f"reverse output missing or modified: {name}")
    if load_json(root / "cad.json") != report["cad"]:
        raise ValueError("CAD receipt mismatch")
    cad = report["cad"]
    if (
        cad["interface_patches"] != report["fit"]["lumen"]["patches"]
        or not 0 <= cad["max_interface_pole_gap_mm"] <= 1e-7
    ):
        raise ValueError("shared interface validation failed")
    limit = report["sampled_error_limit_mm"]
    for side in ("lumen", "exterior"):
        for metric in ("stl_to_fit_mm", "fit_to_stl_mm"):
            distance = report["fit"][side][metric]["max"]
            if (
                not math.isfinite(distance)
                or distance < 0
                or (limit is not None and distance > limit)
            ):
                raise ValueError("invalid sampled error or error limit exceeded")
    if "mesh" in report:
        from .bundle import check as check_mesh
        from .topology import audit_bundle

        if check_mesh(root / "mesh") != report["mesh"]:
            raise ValueError("mesh report mismatch")
        actual = audit_bundle(root / "mesh")
        if not actual["strict_pass"] or actual != load_json(root / "topology.json"):
            raise ValueError("mesh topology mismatch")
    return report
