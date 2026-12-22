"""Conservative, opt-in local reuse of independently verified mesh bundles.

A cache is not a signature or a substitute for numerical solver validation.
Every hit is checked against current inputs and the stored geometry, and
materialized into a fresh output directory (never linked to the cache).
"""
import hashlib
import json
import os
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from . import cad
from .bundle import _hash, _write_json, check
from .config import load_json

DEPS = ("numpy", "meshio", "scipy", "scikit-image", "vtk", "tetgen",
        "netgen-mesher", "gmsh", "libigl", "pymmg")
ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
       "PETSC_OPTIONS", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PATH")


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def runtime_identity():
    package = Path(__file__).resolve().parent
    versions = {}
    for name in DEPS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"format": 1, "python": sys.version, "platform": platform.platform(),
            "source": {p.relative_to(package).as_posix(): _hash(p)
                       for p in sorted(package.rglob("*.py"))},
            "versions": versions, "environment": {k: os.environ.get(k) for k in ENV}}


def case_identity(config, digest, runtime):
    # Match the resolved CAD algorithm and thread count published in recipe.json.
    config = dict(config, geometry=cad.defaults(config["geometry"]))
    binaries = {}
    if "adapt" in config:
        from .adapt import executable

        path = Path(executable()).resolve(strict=True)
        binaries["mmg3d"] = {"path": str(path), "sha256": _hash(path)}
    if "meshopt" in config:
        from .pdeopt import _backend

        path, sha = _backend()
        binaries["meshopt"] = {"path": str(path), "sha256": sha}
    identity = {"recipe": config, "geometry_sha256": digest,
                "runtime": runtime, "binaries": binaries}
    return _digest(identity), identity


def _inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("cache bundle is not an ordinary directory")
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError("cache bundle contains a symlink or special file")
        if p.is_file():
            result[p.relative_to(root).as_posix()] = _hash(p)
    return result


def _match(bundle, identity):
    if load_json(bundle / "recipe.json") != identity["recipe"]:
        raise ValueError("cached recipe does not match requested recipe")
    manifest = bundle / "manifest.json"
    if (bundle / "hybrid.json").is_file():
        manifest = bundle / "tet4" / "manifest.json"
    if load_json(manifest).get("source_sha256") != identity["geometry_sha256"]:
        raise ValueError("cached geometry digest differs from requested input")
    return check(bundle)


def _entry(root, key, identity):
    entry = root / key
    if entry.is_symlink() or not entry.is_dir():
        raise ValueError("invalid cache entry directory")
    if {p.name for p in entry.iterdir()} != {"receipt.json", "bundle"}:
        raise ValueError("invalid cache entry file set")
    receipt_path = entry / "receipt.json"
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("invalid cache receipt")
    receipt = load_json(receipt_path)
    if receipt.get("format") != 1 or receipt.get("key") != key or receipt.get("identity") != identity:
        raise ValueError("cached case identity mismatch")
    bundle = entry / "bundle"
    if _inventory(bundle) != receipt.get("sha256"):
        raise ValueError("cached bundle checksum mismatch")
    return bundle, _match(bundle, identity)


def restore(root, key, identity, destination):
    """Return None on a clean miss; never silently accept or replace a bad entry."""
    entry = root / key
    if not entry.exists() and not entry.is_symlink():
        return None
    source, report = _entry(root, key, identity)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=".eonmesh-cache-copy-") as tmp:
        copy = Path(tmp) / "bundle"
        shutil.copytree(source, copy)
        if _inventory(copy) != _inventory(source):
            raise ValueError("cached bundle changed during copy")
        if _match(copy, identity) != report:
            raise ValueError("cached copy failed semantic verification")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        copy.rename(destination)
    return report


def store(root, key, identity, source):
    """Atomically publish a complete case. Race winners must verify independently."""
    root.mkdir(parents=True, exist_ok=True)
    source = Path(source)
    if (root / key).exists() or (root / key).is_symlink():
        _entry(root, key, identity)
        return
    _match(source, identity)
    expected = _inventory(source)
    with TemporaryDirectory(dir=root, prefix=".eonmesh-cache-stage-") as tmp:
        stage = Path(tmp) / "entry"
        stage.mkdir()
        shutil.copytree(source, stage / "bundle")
        if _inventory(stage / "bundle") != expected:
            raise ValueError("mesh changed while publishing cache entry")
        _match(stage / "bundle", identity)
        _write_json(stage / "receipt.json", {"format": 1, "key": key,
                                            "identity": identity, "sha256": expected})
        try:
            stage.rename(root / key)
        except OSError:
            if not (root / key).exists():
                raise
            _entry(root, key, identity)
