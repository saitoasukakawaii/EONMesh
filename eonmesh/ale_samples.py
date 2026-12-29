"""Read SI fluid histories against a verified, fixed Tet4 reference mesh."""

import csv
from pathlib import Path

import numpy as np

from .bundle_io import _hash
from .fsi_estimate import _field


def _times(values):
    t = np.asarray(values)
    if t.ndim != 1 or len(t) < 2 or t.dtype.kind not in "fiu":
        raise ValueError("expected at least two sample times")
    t = t.astype(float)
    dt = np.diff(t)
    if not np.isfinite(t).all() or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("sample times must be finite and strictly increasing")
    return t


def _npz(path, fluid, n):
    with np.load(path, allow_pickle=False) as z:
        names = set(z.files)
        if (
            len(names) != len(z.files)
            or not {"time_s", "velocity_m_s"} <= names
            or names - {"time_s", "velocity_m_s", "displacement_m", "pressure_pa", "global_ids"}
        ):
            raise ValueError("invalid ALE history arrays")
        t = _times(z["time_s"])
        order = fluid.global_ids
        if "global_ids" in names:
            ids = z["global_ids"]
            if (
                ids.dtype.kind not in "iu"
                or ids.ndim != 1
                or not np.array_equal(np.sort(ids), fluid.global_ids)
            ):
                raise ValueError("global_ids must cover the fluid nodes exactly once")
            n, order = len(ids), np.argsort(ids)
        fields = {}
        for name in ("velocity_m_s", "displacement_m", "pressure_pa"):
            if name not in names:
                continue
            a = z[name]
            shape = (len(t), n) if name == "pressure_pa" else (len(t), n, 3)
            if a.dtype.kind not in "fiu" or a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"invalid ALE history for {name}")
            fields[name] = a[:, order].astype(float, copy=False)
    u = fields["velocity_m_s"]
    d = fields.get("displacement_m")
    p = fields.get("pressure_pa")
    for i, time in enumerate(t):
        xyz = fluid.points if d is None else fluid.points + d[i]
        yield float(time), xyz, u[i], None if p is None else p[i]


def _solver(path, fluid, hashes):
    """Read exactly the recorded steps. Validate reference identity for every VTU."""
    csv_path = path / "result.csv"
    hashes[csv_path.name] = _hash(csv_path)
    with csv_path.open(encoding="utf8", newline="") as stream:
        records = csv.DictReader(stream)
        if (
            not records.fieldnames
            or len(set(records.fieldnames)) != len(records.fieldnames)
            or not {"step", "time", "accepted_dt"} <= set(records.fieldnames)
        ):
            raise ValueError("invalid solver history header")
        rows = list(records)
    try:
        t = _times([float(r["time"]) for r in rows])
        steps = np.array([int(r["step"]) for r in rows])
        dt = np.array([float(r["accepted_dt"]) for r in rows])
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid solver history values") from exc
    if (
        steps[0] < 1
        or np.any(np.diff(steps) != 1)
        or not np.isfinite(dt).all()
        or dt.min() <= 0
        or not np.allclose(np.diff(t), dt[1:], atol=0, rtol=1e-10)
    ):
        raise ValueError("solver step sequence or time intervals differ")
    for k, time in zip(steps, t):
        file = path / f"result_step{k}.vtu"
        hashes[file.name] = _hash(file)
        row = _field(fluid, file, "mesh_displacement", 1e-10)
        yield (
            float(time),
            fluid.points + row["mesh_displacement"],
            row["velocity"],
            row["pressure"][:, 0],
        )


def samples(path, fluid, n, evidence):
    """Stream time, coordinates, velocity and optional pressure in fluid-local order."""
    path = Path(path)
    hashes = {}
    if path.is_dir():
        evidence["input"] = "eonsim_fsi"
        yield from _solver(path, fluid, hashes)
        base = path
    else:
        evidence["input"] = "nodal_history"
        hashes["history"] = _hash(path)
        yield from _npz(path, fluid, n)
        base = None
    if any(_hash(path if base is None else base / name) != value for name, value in hashes.items()):
        raise ValueError("ALE inputs changed while reading")
    evidence["input_sha256"] = hashes
