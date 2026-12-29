"""Per-channel ALE geometry, volume balance and subdivision indicators.

Balances refer to linear motion between samples and linearly interpolated
P1 velocities. The internal flux projection leaves all boundary data intact.
"""

from pathlib import Path

import meshio
import numpy as np

from .ale_samples import samples
from .ale_transport import FaceBalance, area
from .bundle_io import _hash
from .domains import split
from .fsi_study import wall_shear
from .mesh_archive import publish, replay
from .partition import _load
from .quality import _metrics
from .schema import FLUID, WALL, keys, load_json, number
from .swept_contact import settings as contact_limits
from .topology import channel_key, patch_measure, source_components

RECEIPT = "balance.json"


def settings(options):
    keys(
        options,
        (),
        (
            "weights",
            "swept_contact",
            "min_swept_jacobian",
            "min_mean_ratio",
            "max_relative_imbalance",
            "max_wall_leakage_m3_s",
            "viscosity_pa_s",
        ),
    )
    cfg = dict(weights="area_over_distance", min_swept_jacobian=0.0, min_mean_ratio=0.0)
    cfg["swept_contact"] = contact_limits(options.get("swept_contact", {}))
    for key, value in options.items():
        if key == "swept_contact":
            continue
        if key == "weights":
            if value not in ("area_over_distance", "uniform"):
                raise ValueError("unknown face norm")
            cfg[key] = value
        else:
            cfg[key] = number(value, key, positive=key == "viscosity_pa_s")
            if cfg[key] < 0 or key == "min_mean_ratio" and cfg[key] > 1:
                raise ValueError(f"invalid {key}")
    return cfg


def _boundary(domain, graph):
    """Associate physical triangles and oriented exchange records by node ID."""
    a = np.sort(domain.faces, axis=1)
    order = np.lexsort(a.T[::-1])
    if not np.array_equal(a[order], np.sort(graph.face[graph.boundary], axis=1)):
        raise ValueError("boundary and face incidence differ")
    result = np.empty(len(a), dtype=np.int64)
    result[order] = graph.boundary
    return result


def _channels(domain, graph, boundary):
    face_ids = graph.component[graph.i[boundary]]
    scale = np.ptp(domain.points, axis=0).max()
    groups = []
    for i in np.unique(graph.component):
        selected = face_ids == i
        inlet = selected & (domain.tags == 1)
        patch = patch_measure(domain.points, domain.faces[inlet]) if inlet.any() else {}
        patches = {
            int(tag): np.flatnonzero(selected & (domain.tags == tag))
            for tag in np.unique(domain.tags[selected])
        }
        groups.append((patch, int(i), patches))
    groups.sort(key=lambda row: channel_key(row[0], scale))
    channel = np.empty(len(graph.t), dtype=np.int32)
    rows = []
    for index, (patch, i, patches) in enumerate(groups, 1):
        cells = np.flatnonzero(graph.component == i)
        channel[cells] = index
        record = dict(
            channel=index,
            inlet_centroid_m=patch.get("centroid_m", []),
            cells=len(cells),
            reference_volume_m3=float(graph.reference_volumes[cells].sum()),
            intervals=[],
        )
        rows.append((i, cells, patches, record))
    return channel, rows


def _interval(patches, face_flux, measure, pressure, dt):
    ports = {}
    for tag, face in patches.items():
        value = dict(
            area_end_m2=float(measure[face].sum()), outward_m3_s=float(face_flux[face].sum() / dt)
        )
        if pressure is not None:
            value["pressure_end_pa"] = float(np.average(pressure[face], weights=measure[face]))
        ports[str(tag)] = value
    summary = dict(patches=ports, wall_leakage_m3_s=float(abs(face_flux[patches[WALL]]).sum() / dt))
    if pressure is not None and 1 in patches:
        outlet = [p for tag, p in ports.items() if int(tag) not in (1, WALL)]
        if outlet:
            average = np.average(
                [p["pressure_end_pa"] for p in outlet], weights=[p["area_end_m2"] for p in outlet]
            )
            summary["pressure_drop_end_pa"] = float(ports["1"]["pressure_end_pa"] - average)
    return summary


def _wall_metrics(wall, integrated, magnitude, elapsed, measure, face_data, groups, wall_channel):
    valid = magnitude > 0
    ratio = np.divide(
        np.linalg.norm(integrated, axis=1), magnitude, out=np.ones_like(magnitude), where=valid
    )
    osi = np.clip((1 - ratio) / 2, 0, 0.5)
    tawss = magnitude / elapsed
    for name, values in (
        ("TAWSS_Pa", tawss),
        ("OSI", osi),
        ("OSI_defined", valid.astype(np.int32)),
    ):
        result = np.zeros(len(wall), dtype=values.dtype)
        result[wall] = values
        face_data[name] = [result]
    for _, _, _, row in groups:
        selected = wall_channel == row["channel"]
        defined = valid & selected
        row["wall"] = dict(
            TAWSS_Pa=float(np.average(tawss[selected], weights=measure[selected])),
            OSI=float(np.average(osi[defined], weights=measure[defined]))
            if defined.any()
            else None,
            valid_osi_reference_area_fraction=float(
                measure[defined].sum() / measure[selected].sum()
            ),
        )


def _compute(source, history, options):
    source = Path(source)
    digest = _hash(source / "manifest.json")
    cfg = settings(options)
    p, t, r, analysis, tags, _ = _load(source)
    domain = split(p, t, r, analysis, tags)[0]
    cells = np.flatnonzero(r == FLUID)
    graph = FaceBalance(
        domain.points,
        domain.cells,
        weights=cfg["weights"],
        swept_contact=cfg["swept_contact"],
        fluid_components=source_components(source),
    )
    boundary = _boundary(domain, graph)
    channel, groups = _channels(domain, graph, boundary)
    face_channel = channel[graph.i[boundary]]
    wall = domain.tags == WALL
    owners = graph.i[boundary[wall]]
    min_q = np.full(len(cells), np.inf)
    min_j = np.full(len(cells), np.inf)
    peak = np.zeros(len(cells))
    max_exchange = np.zeros(len(graph.i))
    max_correction = np.zeros(len(graph.i))
    report = dict(
        format=1,
        settings=cfg,
        source_manifest_sha256=digest,
        channels=[v[-1] for v in groups],
        time_s=[],
        swept_contact=[],
    )
    prev = tau = None
    mu = cfg.get("viscosity_pa_s")
    if mu is not None:
        integrated = np.zeros((len(owners), 3))
        magnitude = np.zeros(len(owners))
    for time, xyz, u, pressure in samples(history, domain, len(p), report):
        report["time_s"].append(time)
        q = _metrics(xyz, domain.cells)[1]
        np.minimum(min_q, q, out=min_q)
        if q.min() < cfg["min_mean_ratio"]:
            raise ValueError(f"fluid mean ratio below floor at {time:g} s")
        av = area(xyz[domain.faces])
        measure = np.linalg.norm(av, axis=1)
        if mu is not None:
            next_tau = wall_shear(domain, xyz, u, mu, owners, av[wall] / measure[wall, None])
        if prev is not None:
            start, old, u0 = prev
            dt = time - start
            contact = dict(start_s=start, end_s=time)
            try:
                before, after, raw, swept, jac, when = graph.step_geometry(
                    old, xyz, u, dt, initial_velocity=u0, contact_report=contact
                )
            except ValueError as exc:
                raise ValueError(f"ALE interval [{start:g}, {time:g}] s: {exc}") from exc
            report["swept_contact"].append(contact)
            if jac.min() < cfg["min_swept_jacobian"]:
                raise ValueError(f"swept Jacobian below floor on [{start:g}, {time:g}] s")
            np.minimum(min_j, jac, out=min_j)
            corrected, defect, drift = graph.recover_components(before, after, raw)
            adjusted = after - before + graph.net(corrected)
            gcl = graph.net(swept) - (after - before)
            cell_error = abs(defect) / ((before + after) / 2)
            np.maximum(peak, cell_error, out=peak)
            np.maximum(max_exchange, abs(raw) / dt, out=max_exchange)
            np.maximum(max_correction, abs(corrected - raw) / dt, out=max_correction)
            pressure_face = pressure[domain.faces].mean(axis=1) if pressure is not None else None
            for i, selected, patches, row in groups:
                v0, v1 = float(before[selected].sum()), float(after[selected].sum())
                worst = selected[np.argmin(jac[selected])]
                interval = _interval(patches, raw[boundary], measure, pressure_face, dt)
                interval.update(
                    start_s=start,
                    end_s=time,
                    volume_start_m3=v0,
                    volume_end_m3=v1,
                    imbalance_m3=float(drift[i]),
                    relative_imbalance=float(abs(drift[i]) / max(v0, v1)),
                    max_cell_relative_defect=float(cell_error[selected].max()),
                    max_cell_projected_defect_m3=float(abs(adjusted[selected]).max()),
                    max_gcl_error_m3=float(abs(gcl[selected]).max()),
                    min_swept_jacobian=float(jac[worst]),
                    worst_global_cell=int(cells[worst]),
                    worst_time_s=float(start + when[worst] * dt),
                )
                for name in ("relative_imbalance", "wall_leakage_m3_s"):
                    if interval[name] > cfg.get("max_" + name, np.inf):
                        raise ValueError(
                            f"channel {row['channel']} {name} exceeds limit at {time:g} s"
                        )
                row["intervals"].append(interval)
            if mu is not None:
                integrated += 0.5 * dt * (tau + next_tau)
                magnitude += (
                    0.5 * dt * (np.linalg.norm(tau, axis=1) + np.linalg.norm(next_tau, axis=1))
                )
        prev = time, xyz, u
        if mu is not None:
            tau = next_tau

    for _, selected, _, row in groups:
        row.update(
            min_mean_ratio=float(min_q[selected].min()),
            min_swept_jacobian=float(min_j[selected].min()),
            max_relative_imbalance=max(s["relative_imbalance"] for s in row["intervals"]),
            max_wall_leakage_m3_s=max(s["wall_leakage_m3_s"] for s in row["intervals"]),
        )
    face_data = {
        "BoundaryID": [domain.tags],
        "ChannelID": [face_channel],
        "MaxAbsRelativeFlux_m3_s": [max_exchange[boundary]],
    }
    if mu is not None:
        if len(report["time_s"]) < 3:
            raise ValueError("wall shear integration requires at least three samples")
        weights = np.linalg.norm(area(domain.points[domain.faces[wall]]), axis=1)
        _wall_metrics(
            wall,
            integrated,
            magnitude,
            time - report["time_s"][0],
            weights,
            face_data,
            groups,
            face_channel[wall],
        )
    nodes, local = np.unique(domain.faces, return_inverse=True)
    meshes = {
        "fluid.vtu": meshio.Mesh(
            domain.points,
            [("tetra", domain.cells)],
            cell_data={
                "GlobalCellID": [cells],
                "ChannelID": [channel],
                "MinMeanRatio": [min_q],
                "MinSweptJacobian": [min_j],
                "MaxRelativeDefect": [peak],
            },
            point_data={"GlobalNodeID": domain.global_ids},
        ),
        "patches.vtu": meshio.Mesh(
            domain.points[nodes],
            [("triangle", local.reshape(-1, 3))],
            cell_data=face_data,
            point_data={"GlobalNodeID": domain.global_ids[nodes]},
        ),
    }
    error = np.zeros(len(t))
    error[cells] = peak
    neighbor = np.full(len(graph.i), -1, dtype=np.int64)
    neighbor[graph.inner] = cells[graph.j[graph.inner]]
    arrays = {
        "indicators.npz": dict(error=error),
        "exchanges.npz": dict(
            global_face=domain.global_ids[graph.face],
            owner=cells[graph.i],
            neighbor=neighbor,
            channel=channel[graph.i],
            max_relative_flux_m3_s=max_exchange,
            max_correction_m3_s=max_correction,
            last_raw_m3=raw,
            last_projected_m3=corrected,
        ),
    }
    if _hash(source / "manifest.json") != digest:
        raise ValueError("source changed during ALE audit")
    return meshes, arrays, report


def export(source, history, options, out):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return publish(out, RECEIPT, *_compute(source, history, options))


def verify(source, history, out):
    options = load_json(Path(out) / RECEIPT).get("settings")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        meshes, arrays, report = _compute(source, history, options)
        if "swept_contact" not in options:
            report["settings"].pop("swept_contact")
            report.pop("swept_contact")
        return replay(out, RECEIPT, meshes, arrays, report)
