"""Planar P1 Poisson inlet profiles with separate signed fluxes per lumen."""

import csv
import json
from pathlib import Path

import meshio
import numpy as np

from .bundle_io import _hash
from .channel_transfer import identify
from .mesh_archive import publish, replay
from .mortar import _trace
from .partition import _load
from .schema import WALL, keys, load_json, number
from .topology import _surface, patch_measure, source_components

RECEIPT = "profile.json"
TABLE = "inlet.dat"


def settings(raw):
    """Read SI times and one signed inward flow column per channel."""
    keys(raw, ("profile", "period", "samples"))
    if raw["profile"] != "poisson":
        raise ValueError("expected the poisson inlet profile")
    period = number(raw["period"], "inlet period")
    rows = raw["samples"]
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], list):
        raise ValueError("expected inlet time and flow samples")
    width = len(rows[0])
    if width not in (2, 3):
        raise ValueError("expected one or two inlet flow columns")
    samples = []
    for row in rows:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("inconsistent inlet sample columns")
        t, *q = (number(x, "inlet sample", positive=False) for x in row)
        if (not samples and t != 0) or (samples and t <= samples[-1][0]) or t > period:
            raise ValueError("inlet times must increase from zero within one period")
        samples.append([t, *q])
    if samples[-1][0] < period:
        samples.append([period, *samples[0][1:]])
    if len(samples) < 3 or samples[-1][1:] != samples[0][1:]:
        raise ValueError("each inlet needs at least two phases and exact cyclic closure")
    return dict(profile="poisson", period=period, samples=samples)


def _rim(faces):
    edges = np.concatenate([faces[:, [k, (k + 1) % 3]] for k in range(3)])
    unique, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    ids, degree = np.unique(unique[count == 1], return_counts=True)
    if not len(ids) or (degree != 2).any() or (count > 2).any():
        raise ValueError("expected closed inlet rim loops")
    return ids


def _shape(points, faces):
    """Solve -Laplacian w = 1 with homogeneous rim data on a flat trace."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    p, f, x, area, normals = _trace(points, faces, "inlet")
    if _surface(f)["components"] != 1:
        raise ValueError("each lumen needs one edge-connected inlet")
    rim = _rim(f)
    free = np.setdiff1d(np.arange(len(p)), rim)
    if not len(free):
        raise ValueError("inlet needs interior nodes for a clamped P1 profile")
    vector = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) * 0.5
    total = vector.sum(axis=0)
    if not np.isfinite(total).all() or not np.linalg.norm(total):
        raise ValueError("inconsistent inlet area vectors")
    n = total / np.linalg.norm(total)
    span = np.ptp(p, axis=0).max()
    if (
        np.max(np.abs((p - p[0]) @ n)) > 1e-10 * span
        or np.linalg.norm(normals - n, axis=1).max() > 1e-8
    ):
        raise ValueError("a Poisson inlet must lie on one oriented plane")

    # Physical tangential gradients, one per vertex opposite an oriented edge.
    edges = x[:, [2, 0, 1]] - x[:, [1, 2, 0]]
    grad = np.cross(normals[:, None], edges) / (2 * area[:, None, None])
    local = (grad @ grad.swapaxes(1, 2)) * area[:, None, None]
    K = coo_matrix(
        (local.ravel(), (np.repeat(f, 3, axis=1).ravel(), np.tile(f, (1, 3)).ravel())),
        shape=(len(p), len(p)),
    ).tocsr()
    rhs = np.bincount(f.ravel(), weights=np.repeat(area / 3, 3))
    w = np.zeros(len(p))
    w[free] = spsolve(K[free][:, free], rhs[free])
    if not np.isfinite(w).all() or np.any(w[free] < 0):
        raise ValueError("nonfinite or negative discrete Poisson inlet shape")

    # Reintegrate weak rows with element gradients before normalization.
    gradient = np.einsum("ni,nij->nj", w[f], grad)
    action = area[:, None] * np.einsum("nij,nj->ni", grad, gradient)
    rows = np.bincount(f.ravel(), weights=action.ravel())
    residual = float(np.max(np.abs(rows[free] / rhs[free] - 1)))
    if not np.isfinite(residual) or residual > 1e-8:
        raise ValueError("Poisson inlet weak residual exceeds tolerance")
    volume_rate = float((vector @ n) @ w[f].mean(axis=1))
    if not np.isfinite(volume_rate) or volume_rate <= 0:
        raise ValueError("nonpositive integrated inlet shape")
    unit = -n * (w / volume_rate)[:, None]
    unit[rim] = 0.0
    info = dict(
        **patch_measure(p, f),
        points=len(p),
        triangles=len(f),
        rim_nodes=len(rim),
        free_nodes=len(free),
        outward_normal=n.tolist(),
        max_relative_weak_residual=residual,
    )
    return unit, rim, info


def _profiles(source):
    """Use the same inlet-centroid channel ordering as conservative transfers."""
    p, t, r, analysis, tags, _ = _load(source)
    count = source_components(source)
    labels = identify(p, t, r, analysis, tags, count)
    inlet = tags == 1
    if not inlet.any():
        raise ValueError("mesh has no physical inlet tag 1")
    ids, reverse = np.unique(analysis.faces[inlet], return_inverse=True)
    faces = reverse.reshape(-1, 3)
    points = p[ids]
    face_labels = labels[analysis.owners[inlet]]
    if set(face_labels) != set(range(1, count + 1)):
        raise ValueError("inlet channel labels differ from the declared mesh")
    velocities = np.zeros_like(points)
    rim = np.zeros(len(ids), dtype=np.int32)
    channels = np.zeros_like(rim)
    patches = []
    for k in range(1, count + 1):
        local, inv = np.unique(faces[face_labels == k], return_inverse=True)
        if channels[local].any():
            raise ValueError("inlet channels share nodes")
        unit, boundary, info = _shape(points[local], inv.reshape(-1, 3))
        velocities[local] = unit
        channels[local] = k
        rim[local[boundary]] = 1
        patches.append(dict(channel=k, **info))
    shared = np.isin(ids, analysis.faces[tags == WALL])
    if not np.array_equal(rim.astype(bool), shared):
        raise ValueError("inlet rim disagrees with the wall constraints")
    return points, faces, channels, rim, velocities, patches


def _integral(t, values):
    return float(np.diff(t) @ ((values[:-1] + values[1:]) * 0.5))


def _audit(points, faces, channels, rim, velocity, samples, patches):
    """Reintegrate P1 velocities on oriented triangles, separately per patch."""
    if not np.isfinite(velocity).all() or np.any(velocity[rim == 1] != 0):
        raise ValueError("invalid velocity or unclamped inlet rim")
    a, b, c = points[faces.T]
    area = np.cross(b - a, c - a) * 0.5
    t = samples[:, 0]
    for patch in patches:
        k = patch["channel"]
        mask = channels[faces[:, 0]] == k
        if (channels[faces[mask]] != k).any():
            raise ValueError("inlet triangle joins separate channels")
        measured = np.array(
            [
                -np.einsum("ij,ij->", area[mask], v[faces[mask]].mean(axis=1))
                for v in velocity.swapaxes(0, 1)
            ]
        )
        target = samples[:-1, k]
        err = np.abs(measured - target)
        if not np.isfinite(err).all() or (err > 2e-11 * np.abs(target)).any():
            raise ValueError(f"inlet channel {k} signed flux mismatch")
        patch.update(
            inward_flow_m3_s=measured.tolist(),
            inward_volume_m3=_integral(t, np.r_[measured, measured[0]]),
            max_flow_error_m3_s=float(err.max()),
        )


def _numbers(values):
    return " ".join(format(float(v), ".17g") for v in values)


def _table(points, faces, velocity, t, total, area):
    # EONSim stores each node's coordinate followed by its unique phases.
    # The last knot only closes the period. Positive prescribed flow enters
    # the fluid and therefore has a negative outward integrated flux.
    metadata = [t[-1], area, -_integral(t, total), *t[:-1]]
    if not np.isfinite(metadata).all():
        raise ValueError("nonfinite nodal inlet metadata")
    lines = [
        f"EON_NODAL_INLET_V1 SI LPS 1 {len(points)} {len(faces)} {len(t) - 1}",
        _numbers(metadata),
    ]
    for x, v in zip(points, velocity, strict=True):
        lines.append(_numbers(x) + " " + _numbers(v.ravel()))
    lines.extend(" ".join(map(str, row)) for row in faces)
    return ("\n".join(lines) + "\n").encode("ascii")


def prepare(source, raw):
    root, cfg = Path(source), settings(raw)
    identity = _hash(root / "manifest.json")
    points, faces, channels, rim, unit, patches = _profiles(root)
    samples = np.asarray(cfg["samples"], dtype=float)
    if samples.shape[1] != len(patches) + 1:
        raise ValueError("supply one signed inlet flow per declared channel at each time")
    if max(len(faces), len(points) * len(samples)) > np.iinfo(np.int32).max // 3:
        raise ValueError("nodal inlet exceeds the EONSim MPI count limit")
    t, total = samples[:, 0], samples[:, 1:].sum(axis=1)
    rates = samples[:-1, channels].T
    velocity = unit[:, None, :] * rates[:, :, None]
    velocity[rim == 1] = 0.0
    _audit(points, faces, channels, rim, velocity, samples, patches)
    area = sum(patch["area_m2"] for patch in patches)
    table = _table(points, faces, velocity, t, total, area)
    inlet = dict(
        tag=1,
        flow_rate=dict(
            nodal_file=TABLE, period=cfg["period"], samples=np.column_stack((t, total)).tolist()
        ),
    )
    info = dict(
        format=1,
        settings=cfg,
        source_manifest_sha256=identity,
        channels=patches,
        area_m2=area,
        inward_volume_m3=_integral(t, total),
        phases=len(t) - 1,
        max_speed_m_s=float(np.linalg.norm(velocity, axis=2).max()),
    )
    view = meshio.Mesh(
        points,
        [("triangle", faces)],
        point_data=dict(
            rim=rim,
            channel=channels,
            velocity_per_flow_m_inv2=unit,
            first_phase_velocity_m_s=velocity[:, 0],
        ),
    )
    if _hash(root / "manifest.json") != identity:
        raise ValueError("input mesh changed during inlet generation")
    return inlet, table, info, view


class TraceAudit:
    """Recheck individual nodal values and fluxes from EONSim endpoint fields."""

    def __init__(self, fluid, profile, cfg):
        self.samples = np.asarray(cfg["samples"], dtype=float)
        self.ids, local = np.unique(fluid.faces[fluid.tags == 1], return_inverse=True)
        self.points = profile.points
        self.faces = profile.cells[0].data
        if not np.array_equal(fluid.points[self.ids], self.points) or not np.array_equal(
            local.reshape(-1, 3), self.faces
        ):
            raise ValueError("solver inlet triangulation differs from profile")
        self.unit = profile.point_data["velocity_per_flow_m_inv2"]
        self.channels = profile.point_data["channel"]
        self.length = float(np.ptp(self.points, axis=0).max())
        self.peaks = np.abs(self.samples[:, 1:]).max(axis=0)

    def measure(self, time_s, fields):
        t = self.samples[:, 0]
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError("invalid solver sample time")
        phase = time_s % t[-1]
        v = fields["velocity"][self.ids]
        d = fields["mesh_displacement"][self.ids]
        if (
            not np.isfinite(v).all()
            or not np.isfinite(d).all()
            or np.max(abs(d)) > 1e-11 * self.length
        ):
            raise ValueError("nonfinite field or moving prescribed inlet")
        a, b, c = (self.points + d)[self.faces.T]
        flux = -np.einsum("ij,ij->i", np.cross(b - a, c - a) * 0.5, v[self.faces].mean(axis=1))
        result = []
        for k, peak in enumerate(self.peaks, 1):
            mask = self.channels == k
            target = float(np.interp(phase, t, self.samples[:, k]))
            actual = float(flux[self.channels[self.faces[:, 0]] == k].sum())
            error = float(np.abs(v[mask] - self.unit[mask] * target).max())
            if (
                not np.isfinite([error, actual]).all()
                or abs(actual - target) > 5e-10 * peak
                or error > 5e-10 * peak * np.abs(self.unit[mask]).max()
            ):
                raise ValueError(f"solver velocity or flow differs on inlet channel {k}")
            result.append(
                dict(
                    channel=k, expected_m3_s=target, measured_m3_s=actual, max_nodal_error_m_s=error
                )
            )
        return result


def _history(source, results, view, cfg):
    from . import paired_series
    from .domains import split
    from .fsi_estimate import _field, _mapped_field

    root = Path(results)
    fluid = split(*_load(Path(source))[:5])[0]
    audit = TraceAudit(fluid, view, cfg)
    history = root / "result.csv"
    digest = {history.name: _hash(history)}
    with history.open() as stream:
        reader = csv.DictReader(stream)
        if not {"step", "time", "accepted_dt"}.issubset(reader.fieldnames or ()):
            raise ValueError("solver history lacks step or accepted times")
        rows = list(reader)
    if not rows:
        raise ValueError("empty solver history")
    index_path = root / "result.pvd"
    sequence = None
    if index_path.exists():
        digest[index_path.name] = _hash(index_path)
        sequence = paired_series.time_series(index_path)
        if len(sequence) != len(rows):
            raise ValueError("solver PVD time series and history length differ")
    if (root / "case.json").exists():
        digest["case.json"] = _hash(root / "case.json")
        case = load_json(root / "case.json")
        if "fsi" in case and case["fsi"].get("steps") != len(rows):
            raise ValueError("incomplete solver history")
    previous, samples, ranks = 0.0, [], None
    for k, row in enumerate(rows, 1):
        time = float(row["time"])
        if (
            int(row["step"]) != k
            or not time > previous
            or not np.isclose(time - previous, float(row["accepted_dt"]), rtol=1e-9, atol=0)
        ):
            raise ValueError("invalid solver step chronology")
        stem = f"result_step{k}"
        serial, parallel = root / (stem + ".vtu"), root / (stem + ".pvtu")
        if serial.exists() == parallel.exists():
            raise ValueError("expected one serial or parallel solver field per step")
        path = parallel if parallel.exists() else serial
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected a regular local solver field")
        if sequence is not None and sequence[k - 1] != (time, path.resolve()):
            raise ValueError("solver PVD time or step identity differs")
        digest[path.name] = _hash(path)
        if path == serial:
            width = 1
            fields = _field(fluid, path, "mesh_displacement", 1e-10)
        else:
            index = paired_series._index(path)
            parts = index.findall("./PUnstructuredGrid/Piece")
            width = len(parts)
            if index.attrib.get("type") != "PUnstructuredGrid" or width < 2:
                raise ValueError("invalid parallel inlet field index")
            for rank, part in enumerate(parts):
                name = f"{stem}_rank{rank}.vtu"
                if part.attrib.get("Source") != name or (root / name).is_symlink():
                    raise ValueError("unexpected MPI inlet field piece")
                digest[name] = _hash(root / name)
            mesh = paired_series.read_field(path)
            if (mesh.get_cell_data("physical_tag", "tetra") != fluid.region).any():
                raise ValueError("MPI inlet field contains other materials")
            fields = _mapped_field(fluid, mesh, "mesh_displacement", 1e-10)
        if ranks is not None and ranks != width:
            raise ValueError("solver field rank count changed")
        ranks = width
        samples.append(dict(step=k, time_s=time, channels=audit.measure(time, fields)))
        previous = time
    if any(_hash(root / name) != value for name, value in digest.items()):
        raise ValueError("solver history changed during inlet audit")
    return dict(samples=samples, ranks=ranks, sha256=digest)


def _archive(source, options, out, writer, results):
    inlet, table, info, view = prepare(source, options)
    if results is not None:
        info["history"] = _history(source, results, view, info["settings"])
    views = {
        TABLE: table,
        "inlet.json": (
            json.dumps(inlet, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode(),
    }
    return writer(out, RECEIPT, {"profile.vtu": view}, {}, info, views=views)


def export(source, options, out, *, results=None):
    return _archive(source, options, out, publish, results)


def verify(source, out, *, results=None):
    receipt = load_json(Path(out) / RECEIPT)
    if ("history" in receipt) != (results is not None):
        raise ValueError("supply the same optional solver results as for inlet generation")
    return _archive(source, receipt["settings"], out, replay, results)
