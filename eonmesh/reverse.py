"""Reconstruct conforming two-solid spline CAD from a closed hollow vessel STL."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .config import load_json, number
from .reverse_check import digest


def inspect(path, units="mm"):
    from .reverse_wall import load_wall, port_order

    _, _, ports, info = load_wall(path, units)
    return dict(info, default_port_order=port_order(ports))


def _executables(mmgs, python):
    mmgs = mmgs or os.environ.get("EONMESH_MMGS") or shutil.which("mmgs") or shutil.which("mmgs_O3")
    python = python or os.environ.get("EONMESH_FREECAD_PYTHON")
    if not python and os.name == "nt":
        base = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        python = next(iter(sorted(base.glob("FreeCAD*/bin/python.exe"), reverse=True)), None)
    if not mmgs or not Path(mmgs).is_file():
        raise ValueError("set --mmgs or EONMESH_MMGS to the MMGS surface executable")
    if not python or not Path(python).is_file():
        raise ValueError(
            "set --freecad-python or EONMESH_FREECAD_PYTHON to Python with FreeCAD, Part and NumPy"
        )
    return str(Path(mmgs).resolve()), str(Path(python).resolve())


def _worker(python, folder):
    worker = Path(__file__).with_name("reverse_freecad.py").resolve()
    try:
        proc = subprocess.run(
            [python, "-I", "-B", "-u", str(worker)], cwd=folder, capture_output=True, timeout=1800
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("FreeCAD timed out after 30 minutes") from exc
    if proc.returncode:
        raise ValueError(
            "FreeCAD export failed: " + (proc.stdout + proc.stderr)[-1500:].decode(errors="replace")
        )


def _recipe(folder, ports, order, size, near, boundary_layer=None):
    from .cad import _model, _topology

    report = load_json(folder / "cad.json")
    with _model(folder / "shared.brep", 0.001, {}) as model:
        bodies, adj = _topology(model)
        if len(bodies) != 2:
            raise ValueError("expected two BREP bodies")
        counts = {i: sum(i in parents for parents in adj.values()) for i in bodies}
        fluid, wall = sorted(bodies, key=counts.get)
        if counts[fluid] != report["fluid"]["faces"] or counts[wall] != report["wall"]["faces"]:
            raise ValueError("inconsistent BREP face count")
        if sum(len(pair) == 2 for pair in adj.values()) != report["interface_patches"]:
            raise ValueError("BREP interface topology changed")
        groups = {}
        found = set()
        centers = np.array([p.center for p in ports])
        for face, parents in adj.items():
            if len(parents) != 1:
                continue
            if model.getType(2, face) != "Plane":
                if parents[0] == fluid:
                    raise ValueError("unexpected exterior lumen face")
                continue
            center = model.occ.getCenterOfMass(2, face)
            port = int(np.linalg.norm(centers - center, axis=1).argmin()) + 1
            if (port, parents[0]) in found:
                raise ValueError("ambiguous planar port after CAD import")
            found.add((port, parents[0]))
            rank = order.index(port)
            if parents[0] == fluid:
                tag = rank + 1 if rank < 2 else 98 + rank
            else:
                tag = 11 if not rank else 12
            groups.setdefault(str(tag), []).append(face)
        if len(found) != 2 * len(order):
            raise ValueError("incomplete CAD port assignment")
    geometry = dict(
        type="cad",
        path="shared.brep",
        algorithm="tetgen" if near is None else "delaunay",
        size=size,
        volumes={"10": [fluid], "20": [wall]},
        surfaces=groups,
    )
    if near is not None:
        geometry["optimize_netgen"] = True
        geometry["near_wall"] = dict(zip(("size", "thickness", "transition"), near))
    if boundary_layer is not None:
        geometry["boundary_layer"] = boundary_layer
    return dict(version=1, units="mm", geometry=geometry)


def _save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def reverse(
    source,
    destination,
    *,
    units="mm",
    order=None,
    patch_size=6.0,
    outer_patch_size=None,
    balls=None,
    size=2.35,
    near=None,
    boundary_layer=None,
    planning=None,
    max_error=None,
    mmgs=None,
    freecad_python=None,
    mesh=False,
    progress=None,
):
    """Publish only after geometric checks and any requested mesh checks pass."""
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"output already exists: {dest}")
    patch_size = number(patch_size, "patch size")
    outer_patch_size = (
        patch_size if outer_patch_size is None else number(outer_patch_size, "outer patch size")
    )
    size = number(size, "size")
    balls = [] if balls is None else list(balls)
    for ball in balls:
        if len(ball) != 5:
            raise ValueError("patch-ball requires x y z radius size")
        for x in ball[:3]:
            number(x, "patch center", positive=False)
        number(ball[3], "patch radius")
        if number(ball[4], "local patch size") >= min(patch_size, outer_patch_size):
            raise ValueError("local patch size must be smaller than both wall patch scales")
    if near is not None:
        if len(near) != 3:
            raise ValueError("near-wall requires size, thickness and transition")
        near = [number(x, "near-wall") for x in near]
        if near[0] >= size:
            raise ValueError("near-wall size must be smaller than size")
    if boundary_layer is not None:
        from .cad_layers import settings

        if near is not None:
            raise ValueError("choose either near-wall or boundary-layer")
        settings({"boundary_layer": boundary_layer, "size": size})
        boundary_layer = dict(boundary_layer)
    if planning is not None:
        from . import cad_plan
        from .config import keys

        keys(planning, (), cad_plan.CONTROLS)
        if planning and near is not None:
            raise ValueError("CAD planning and near-wall are mutually exclusive")
        cad_plan.validate({"type": "cad", "size": size, **planning})
    if max_error is not None:
        max_error = number(max_error, "max error")
    from .reverse_cage import parameterize, reference
    from .reverse_fit import reconstruct
    from .reverse_stl import repaired_stl
    from .reverse_wall import load_wall, port_order

    mmgs, python = _executables(mmgs, freecad_python)
    progress = progress or (lambda msg: None)
    source = Path(source).resolve(strict=True)
    progress("Checking STL topology and annular ports")
    checksum = digest(source)
    p, walls, ports, info = load_wall(source, units)
    order = port_order(ports, order)
    report = dict(
        source_sha256=checksum,
        source_units=units,
        input=info,
        port_order=order,
        patch_size_mm=patch_size,
        patch_balls_mm=balls,
        sampled_error_limit_mm=max_error,
        fit={},
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".reverse-") as tmp:
        base = Path(tmp)
        out = base / "export"
        out.mkdir()
        np.save(base / "centers.npy", np.array([p.center for p in ports]))
        for side, label in [(3, "lumen"), (14, "exterior")]:
            progress("Parameterizing " + label)
            folder = base / label
            folder.mkdir()
            ref = reference(p, walls[side], ports, side)
            scale = patch_size if side == 3 else outer_patch_size
            x, grid = parameterize(ref, folder, mmgs, scale, balls)
            progress("Fitting bicubic patches and checking " + label)
            ctrl, boundary, stats = reconstruct(x, grid, ref)
            if (
                max_error is not None
                and max(stats[key]["max"] for key in ("stl_to_fit_mm", "fit_to_stl_mm")) > max_error
            ):
                raise ValueError(
                    f"{label} exceeds bidirectional sampled error limit {max_error} mm"
                )
            np.savez(base / f"wall{side}.npz", ctrl=ctrl, boundary=boundary, grid=grid)
            report["fit"][label] = dict(stats, patch_size_mm=scale)
        progress("Verifying repaired STL files")
        report["stl"] = repaired_stl(base, ports)
        progress("Sewing STEP solids and sharing BREP faces")
        _worker(python, base)
        report["cad"] = load_json(out / "cad.json")
        cfg = _recipe(out, ports, order, size, near, boundary_layer)
        if planning:
            cfg["geometry"].update(planning)
        _save(out / "recipe.json", cfg)
        if mesh:
            from .bundle import build, check
            from .topology import audit_bundle

            progress(f"Generating conforming Tet4 mesh with {cfg['geometry']['algorithm']}")
            quality = build(out / "recipe.json", out / "mesh")
            audit = audit_bundle(out / "mesh")
            if not audit["strict_pass"] or check(out / "mesh") != quality:
                raise ValueError("mesh verification failed")
            _save(out / "topology.json", audit)
            report["mesh"] = quality
        if digest(source) != checksum:
            raise ValueError("source STL changed during reconstruction")
        report["sha256"] = {
            f.relative_to(out).as_posix(): digest(f) for f in sorted(out.rglob("*")) if f.is_file()
        }
        _save(out / "reverse.json", report)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"output already exists: {dest}")
        out.rename(dest)
    return report
