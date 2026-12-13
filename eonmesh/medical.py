"""Strict local MedicalGeometryBundle v1 import; no EONMedImage runtime dependency."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import _hash, build
from .config import is_outlet, load_json, number, recipe, vector
from .surface_prep import inspect

REQUIRED = {"geometry/lumen.obj", "spatial.json", "anatomy.json", "provenance.json",
            "quality.json", "eonmesh.json"}
OPTIONAL = {"geometry/lumen.vtp"}


def check_medical(directory):
    root = Path(directory)
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("medical bundle contains symlink")
    manifest = load_json(root / "manifest.json")
    if (manifest.get("schema") != "eonmedimage.medical-geometry-bundle"
            or type(manifest.get("version")) is not int or manifest["version"] != 1):
        raise ValueError("unsupported medical geometry schema; dissection research is not a mesh recipe")
    entries = manifest.get("files")
    if not isinstance(entries, dict) or not REQUIRED <= entries.keys() <= REQUIRED | OPTIONAL:
        raise ValueError("invalid medical manifest file set")
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if present != set(entries) | {"manifest.json"}:
        raise ValueError("medical manifest file set mismatch")
    for name, digest in entries.items():
        if not isinstance(digest, str) or _hash(root / name) != digest:
            raise ValueError(f"medical checksum mismatch: {name}")
    spatial = load_json(root / "spatial.json")
    if spatial != {"coordinate_system": "LPS", "units": "mm", "geometry_coordinates": "physical"}:
        raise ValueError("expected physical LPS/mm geometry")
    cfg, source, _, _ = recipe(root / "eonmesh.json")
    g = cfg["geometry"]
    if (cfg["units"] != "mm" or g["type"] != "surface" or
            g["path"] != "geometry/lumen.obj" or source != (root / "geometry/lumen.obj").resolve()):
        raise ValueError("medical recipe must reference its LPS/mm lumen")
    if "face_data" in g or "face_map" in g:
        raise ValueError("medical OBJ must use explicit opening labels")
    anatomy = load_json(root / "anatomy.json")
    ports = anatomy.get("ports")
    if not isinstance(ports, list):
        raise ValueError("invalid medical port list")
    actual = inspect(source)["openings"]
    if len(ports) != len(actual) or len(ports) < 2:
        raise ValueError("medical opening count differs")
    tags, names, expected = set(), set(), []
    for item, found in zip(ports, actual):
        tag, name = item["tag"], item["name"]
        if (type(item["id"]) is not int or item["id"] != found["id"] or
                type(tag) is not int or not (tag == 1 or is_outlet(tag)) or tag in tags or
                not isinstance(name, str) or not name or name in names):
            raise ValueError("invalid medical port semantics")
        center = vector(item["center_mm"], "center_mm")
        area = number(item["area_mm2"], "area_mm2")
        tol = max(1e-8, np.sqrt(area) * 1e-6)
        if (not found["planar"] or np.linalg.norm(center - found["center"]) > tol or
                not np.isclose(area, found["area"], rtol=1e-6, atol=0)):
            raise ValueError("medical opening geometry differs from anatomy")
        tags.add(tag)
        names.add(name)
        expected.append({"id": item["id"], "tag": tag})
    if 1 not in tags or g.get("ports") != expected:
        raise ValueError("medical recipe port labels differ from anatomy")
    wall = anatomy.get("wall_thickness_source")
    if wall != ("user_assumption" if "wall" in g else "not_provided"):
        raise ValueError("medical wall thickness provenance differs from recipe")
    return {"schema": manifest["schema"], "version": 1, "coordinate_system": "LPS",
            "units": "mm", "ports": expected, "wall_thickness_source": wall,
            "source_sha256": entries["geometry/lumen.obj"],
            "manifest_sha256": _hash(root / "manifest.json")}


def build_medical(directory, destination):
    root = Path(directory).absolute()
    before = check_medical(root)
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".eonmesh-medical-") as tmp:
        staging = Path(tmp) / "mesh"
        report = build(root / "eonmesh.json", staging)
        if before != check_medical(root):
            raise ValueError("medical bundle changed during meshing")
        if load_json(staging / "manifest.json")["source_sha256"] != before["source_sha256"]:
            raise ValueError("mesh source digest differs from medical geometry")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        staging.rename(dest)
    return {"medical": before, "mesh": report}
