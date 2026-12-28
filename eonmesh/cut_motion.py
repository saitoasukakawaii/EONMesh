"""Re-cut a fixed spatial background from a moving, material-labeled tetrahedral source."""

from pathlib import Path

import numpy as np

from . import ale_motion, cut_volume, mesh_archive
from .ale_regrid import _field
from .bundle_io import _consistent, _hash, _write_json
from .derived import staging
from .schema import keys, load_json
from .transform import _input


def _run(source, motion, options, dest, *, write):
    keys(options, ("background",), ("motion",))
    cfg = cut_volume.settings(options["background"])
    opts = options.get("motion", {})
    keys(opts, (), ("method", "min_jacobian", "min_mean_ratio"))
    src = Path(source)
    path = Path(motion)
    inputs = (_hash(src / "manifest.json"), _hash(path))
    p, t, r, a, labels, _ = _input(src)
    with np.load(path, allow_pickle=False) as z:
        names = set(z.files)
        if not {"node_ids", "displacement_m", "time_s"} <= names or names - {
            "node_ids",
            "displacement_m",
            "time_s",
            "nodal",
            "cell_density",
        }:
            raise ValueError("invalid moving-cut input fields")
        ids, d, times = z["node_ids"], z["displacement_m"], z["time_s"]
        if (
            d.ndim != 3
            or times.shape != (len(d),)
            or times.dtype.kind not in "fiu"
            or not np.isfinite(times).all()
            or (np.diff(times.astype(float)) <= 0).any()
        ):
            raise ValueError("time_s requires one increasing time per frame")
        nodal = _field(z.get("nodal"), len(p))
        density = _field(z.get("cell_density"), len(t))
    entries = []
    names = {"recut.json", "recut.pvd"}
    records = []
    for time, (current, _, _, ratio, _, step) in zip(
        times, ale_motion.frames(p, t, r, ids, d, **opts), strict=True
    ):
        frame = f"frame_{step['step']:06d}"
        names.add(frame)
        local = (
            None if density is None else density / ratio.reshape((-1,) + (1,) * (density.ndim - 1))
        )
        meshes, arrays, row = cut_volume.generate(
            current, t, r, labels, cfg, nodal=nodal, cell_density=local
        )
        integration = {}
        if density is not None:
            base = density.reshape(len(t), -1)
            values = arrays["fragments.npz"]["DensityP0"].reshape(row["cells"], -1)
            state = arrays["polyhedra.npz"]
            for code in np.unique(r):
                before = r == code
                after = state["regions"] == code
                measure = a.volumes[before]
                residual = abs(state["volumes"][after] @ values[after] - measure @ base[before])
                err = float(np.max(residual / np.maximum(measure @ abs(base[before]), 1.0e-300)))
                if not np.isfinite(err) or err > 2.0e-9:
                    raise ValueError("re-cut changed volume-integrated material mass")
                integration[str(int(code))] = err
        output = mesh_archive.publish if write else mesh_archive.replay
        output(dest / frame, "cut.json", meshes, arrays, row)
        records.append(
            dict(
                **step,
                time_s=float(time),
                cells=row["cells"],
                min_volume_m3=row["min_volume_m3"],
                agglomerated=row.get("agglomerated", 0),
                regional_mass_error=integration,
                cut_sha256=_hash(dest / frame / "cut.json"),
            )
        )
        entries.append(
            f'    <DataSet timestep="{float(time):.17g}" part="0" file="{frame}/polyhedra.vtu"/>'
        )
    if inputs != (_hash(src / "manifest.json"), _hash(path)):
        raise ValueError("moving-cut source changed")
    pvd = "\n".join(
        [
            '<?xml version="1.0"?>',
            '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
            "  <Collection>",
            *entries,
            "  </Collection>",
            "</VTKFile>",
            "",
        ]
    )
    report = dict(
        format=1,
        settings=options,
        source_manifest_sha256=inputs[0],
        motion_sha256=inputs[1],
        frames=records,
    )
    if write:
        _write_json(dest / "recut.json", report)
        (dest / "recut.pvd").write_text(pvd, encoding="utf8")
    if (
        {x.name for x in dest.iterdir()} != names
        or any(x.is_symlink() for x in dest.iterdir())
        or (dest / "recut.pvd").read_text(encoding="utf8") != pvd
        or not _consistent(load_json(dest / "recut.json"), report)
    ):
        raise ValueError("moving-cut replay differs")
    return report


def export(source, motion, options, dest):
    with staging(dest) as stage:
        return _run(source, motion, options, stage, write=True)


def verify(source, motion, dest):
    dest = Path(dest)
    return _run(source, motion, load_json(dest / "recut.json")["settings"], dest, write=False)
