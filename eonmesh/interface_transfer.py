"""Source-bound, replayable nonmatching surface transfer for reference-configuration FSI."""

from pathlib import Path

import meshio
import numpy as np

from .bundle_io import _consistent, _hash, _read, _write_json
from .derived import staging
from .mortar import assemble
from .schema import load_json

_FIELDS = {
    "fluid_points_m",
    "fluid_triangles",
    "solid_points_m",
    "solid_triangles",
    "solid_displacement_m",
}
_FILES = ("transfer.npz", "fluid.vtu", "solid.vtu")


def example(source, dest):
    """Manufacture a nonmatching surface by adding one solid DOF per fluid face."""
    from .partition import _load

    p, _, _, a, _, _ = _load(source)
    wall = a.faces[a.neighbors >= 0]
    if not len(wall):
        raise ValueError("example requires a material interface")
    nodes, inv = np.unique(wall, return_inverse=True)
    fluid = p[nodes]
    f = inv.reshape(-1, 3)
    solid = np.vstack((fluid, fluid[f].mean(axis=1)))
    mids = np.arange(len(f)) + len(fluid)
    s = np.vstack([np.column_stack((f[:, (i + 1) % 3], f[:, i], mids)) for i in range(3)])
    # Non-affine displacement, manufactured pressure ramp acting on the fluid.
    x = (solid - solid.mean(axis=0)) / np.ptp(solid, axis=0).max()
    u = 1e-5 * np.column_stack((x[:, 0] * x[:, 1], x[:, 2] ** 2, x[:, 1] - x[:, 0]))
    a, b, c = fluid[f.T]
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    traction = -normals * (10000.0 + 2000.0 * x[f, 0].mean(axis=1))[:, None]
    with Path(dest).open("xb") as file:
        np.savez_compressed(
            file,
            fluid_points_m=fluid,
            fluid_triangles=f,
            solid_points_m=solid,
            solid_triangles=s,
            solid_displacement_m=np.stack((u, 0.7 * u)),
            fluid_traction_Pa=np.stack((traction, 0.8 * traction)),
        )


def _compute(path):
    digest = _hash(path)
    with np.load(path, allow_pickle=False) as data:
        if (
            set(data.files) not in (_FIELDS | {"fluid_force_N"}, _FIELDS | {"fluid_traction_Pa"})
            or len(data.files) != len(_FIELDS) + 1
        ):
            raise ValueError("expected interface geometry, displacement, and exactly one load")
        op = assemble(
            data["fluid_points_m"],
            data["fluid_triangles"],
            data["solid_points_m"],
            data["solid_triangles"],
        )
        us = data["solid_displacement_m"]
        ff = (
            op.nodal_forces(data["fluid_traction_Pa"])
            if "fluid_traction_Pa" in data
            else data["fluid_force_N"]
        )
        uf, fs, rows = op.apply(us, ff)
    if digest != _hash(path):
        raise ValueError("interface data changed during processing")
    fields = dict(fluid_displacement_m=uf, solid_force_N=fs, fluid_force_N=ff)
    for name, mat in (("fluid_mass", op.mass), ("cross_mass", op.cross)):
        for key in ("data", "indices", "indptr", "shape"):
            fields[name + "_" + key] = np.asarray(getattr(mat, key))

    def surface(p, t, d, f):
        return meshio.Mesh(
            p,
            [("triangle", t)],
            point_data={
                "Displacement_m": d.reshape(-1, len(p), 3)[-1].astype(float),
                "Force_N": f.reshape(-1, len(p), 3)[-1].astype(float),
            },
        )

    views = [surface(op.fluid, op.ft, uf, ff), surface(op.solid, op.st, us, fs)]
    report = dict(
        format=1,
        source_sha256=digest,
        **op.audit,
        frames=rows,
        max_relative_error=max(r["max_relative_error"] for r in rows),
    )
    return fields, views, report


def _equal(x, y):
    return (
        x.shape == y.shape
        and x.dtype.kind == y.dtype.kind
        and (np.array_equal(x, y) if x.dtype.kind != "f" else np.allclose(x, y, rtol=1e-12, atol=0))
    )


def _validate(out, data, views, report):
    if {p.name for p in out.iterdir()} != set(_FILES) | {"interface.json"} or any(
        p.is_symlink() for p in out.iterdir()
    ):
        raise ValueError("interface output file set differs")
    report["sha256"] = {name: _hash(out / name) for name in _FILES}
    if not _consistent(load_json(out / "interface.json"), report):
        raise ValueError("interface transfer receipt differs")
    with np.load(out / _FILES[0], allow_pickle=False) as z:
        if set(z.files) != set(data) or any(not _equal(z[k], v) for k, v in data.items()):
            raise ValueError("interface matrices or transferred fields differ")
    for name, ref in zip(_FILES[1:], views, strict=True):
        v = _read(out / name)
        if (
            not _equal(v.points, ref.points)
            or len(v.cells) != 1
            or v.cells[0].type != "triangle"
            or not _equal(v.cells[0].data, ref.cells[0].data)
            or set(v.point_data) != set(ref.point_data)
            or any(not _equal(v.point_data[k], a) for k, a in ref.point_data.items())
        ):
            raise ValueError("interface visualization differs")
    return report


def export(source, out):
    data, views, report = _compute(Path(source))
    with staging(out) as stage:
        np.savez_compressed(stage / "transfer.npz", **data)
        for name, mesh in zip(_FILES[1:], views, strict=True):
            mesh.write(stage / name)
        report["sha256"] = {name: _hash(stage / name) for name in _FILES}
        _write_json(stage / "interface.json", report)
        _validate(stage, data, views, report)
    return report


def verify(source, out):
    return _validate(Path(out), *_compute(Path(source)))
