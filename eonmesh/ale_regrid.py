"""Substep and remesh a prescribed Tet4 ALE trajectory at valid configurations.

Nodal material samples travel with vertices. Cell densities carry integrated
material per cell. Regridding transfers all columns (including history) in
the same current configuration. This does not integrate a physical PDE.
"""

from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np

from . import channel_transfer as channels
from .ale_motion import METHODS, _extension, segment_minimum
from .bundle import _consistent, _hash, _write_json
from .collision import check_intersections
from .derived import staging, verify_tet, write_tet
from .domains import label_faces, split
from .edge_contraction import _boundary
from .partition import _same_mesh
from .quality import analyze
from .schema import FLUID, keys, load_json, number
from .surface import fill_core, validate_core
from .swept_contact import check_swept
from .swept_contact import settings as contact_limits
from .swept_volume import remesh_jump, segment_balance
from .topology import audit_domains, source_components
from .transform import _input


@dataclass
class State:
    points: np.ndarray
    cells: np.ndarray
    regions: np.ndarray
    tags: np.ndarray
    boundary: np.ndarray
    nodal: np.ndarray | None
    cell_density: np.ndarray | None
    component: np.ndarray | None = None

    @property
    def groups(self):
        return self.regions if self.component is None else self.component

    def trace(self):
        return channels.trace_channels(self.cells, self.component, len(self.points), self.boundary)


def settings(raw):
    cfg = dict(
        method="diffusion",
        remesher="auto",
        min_jacobian=0.1,
        min_mean_ratio=0.0,
        max_remeshes=8,
        max_halvings=8,
        max_pairs=1000000,
        max_cells=500000,
    )
    keys(raw, (), (*cfg, "max_volume_m3", "swept_contact"))
    cfg.update(raw)
    cfg["swept_contact"] = contact_limits(raw.get("swept_contact", {}))
    if cfg["method"] not in METHODS or cfg["remesher"] not in ("auto", "local", "tetgen"):
        raise ValueError("invalid motion method or remesher")
    for k, low, high in (
        ("max_remeshes", 0, 128),
        ("max_halvings", 1, 20),
        ("max_pairs", 1, 10000000),
        ("max_cells", 1, 3000000),
    ):
        if type(cfg[k]) is not int or not low <= cfg[k] <= high:
            raise ValueError("invalid adaptive motion budget " + k)
    if (
        not 0 < number(cfg["min_jacobian"], "min_jacobian") < 1
        or not 0 <= number(cfg["min_mean_ratio"], "min_mean_ratio", positive=False) < 1
    ):
        raise ValueError("invalid adaptive motion quality limit")
    if "max_volume_m3" in cfg:
        number(cfg["max_volume_m3"], "max_volume_m3")
    return cfg


def _patches(state, a):
    """Iterate one closed PLC per fluid component, then the common solid."""
    p, t, r = state.points, state.cells, state.regions
    for dom in split(p, t, r, a, state.tags):
        faces = dom.global_ids[dom.faces]
        if dom.region != FLUID or state.component is None:
            yield dom.region, faces, dom.tags, a.volumes[r == dom.region]
            continue
        membership = channels.trace_channels(t, state.component, len(p), faces)
        for k in (1, 2):
            mask = (membership == k).all(axis=1)
            yield FLUID, faces[mask], dom.tags[mask], a.volumes[state.component == k]


def _refill(state, a, cfg):
    """Remesh each connected volume separately, sharing only immutable traces."""
    p = state.points
    ids = state.boundary
    trace = np.full(len(p), -1)
    trace[ids] = np.arange(len(ids))
    xyz = [p[ids]]
    cells = []
    regions = []
    for region, faces, tags, volume in _patches(state, a):
        nodes, inv = np.unique(faces, return_inverse=True)
        face = inv.reshape(-1, 3)
        q = p[nodes]
        maxvol = cfg.get("max_volume_m3", float(volume.max()))
        if float(volume.sum()) / maxvol > cfg["max_cells"]:
            raise ValueError("remeshing volume exceeds cell budget")
        # Normalize coordinates to avoid unit-dependent absolute tolerances.
        scale = np.max(np.ptp(q, axis=0))
        unit = (q - q[0]) / scale
        fill = fill_core(unit, face, tags, {"max_volume": float(maxvol / scale**3)})
        _, _, mapping = validate_core(unit, face, tags, fill)
        x, c = fill[:2]
        index = np.full(len(x), -1)
        index[mapping] = trace[nodes]
        if np.any(index[mapping] < 0):
            raise ValueError("unknown controlled remesh vertex")
        free = index < 0
        index[free] = sum(len(v) for v in xyz) + np.arange(free.sum())
        xyz.append(x[free] * scale + q[0])
        cells.append(index[c])
        regions.append(np.full(len(c), region))
        if sum(len(block) for block in cells) > cfg["max_cells"]:
            raise ValueError("adaptive motion exceeded cell budget")
    return np.vstack(xyz), np.vstack(cells), np.concatenate(regions), np.arange(len(ids))


def _geometry(state, a, cfg):
    from . import cavity

    p, t, r = state.points, state.cells, state.regions
    if cfg["remesher"] != "tetgen":
        c, reg, ops = cavity.improve(
            p,
            t,
            r,
            dict(
                target=min(1.0, max(0.1, float(a.mean_ratio.min()) * 1.2)),
                passes=1,
                max_operations=32,
                min_quality=1.0e-10,
                enable_44=True,
            ),
        )
        if ops:
            return (p, c, reg, state.boundary), "local"
        if cfg["remesher"] == "local":
            raise ValueError("no quality-improving local remesh")
    return _refill(state, a, cfg), "tetgen"


def _remesh(state, a, cfg):
    p, t, r = state.points, state.cells, state.regions
    (x, c, m, ids), method = _geometry(state, a, cfg)
    if len(c) > cfg["max_cells"]:
        raise ValueError("adaptive motion exceeded cell budget")
    b = analyze(x, c, m, min_mean_ratio=cfg["min_mean_ratio"])
    if not np.array_equal(p[state.boundary], x[ids]):
        raise ValueError("remesh shifted controlled boundary nodes")
    old = np.full(len(p), -1)
    new = np.full(len(x), -1)
    old[state.boundary] = np.arange(len(ids))
    new[ids] = np.arange(len(ids))
    marks = {
        tuple(sorted(ids[old[face]])): int(tag)
        for face, tag, neighbor in zip(a.faces, state.tags, a.neighbors)
        if neighbor < 0
    }
    tags = label_faces(b, marks)
    if _boundary(a, r, old, state.tags) != _boundary(b, m, new, tags) or not np.array_equal(
        np.sort(ids), np.unique(b.faces)
    ):
        raise ValueError("remesh changed oriented faces or material labels")
    report = dict(method=method, before=len(t), after=len(c), min_quality=float(b.mean_ratio.min()))
    component = None
    source, target = r, m
    if state.component is not None:
        component = channels.identify(x, c, m, b, tags, 2, trace=(ids, state.trace()))
        source, target = channels.masks(state.component), channels.masks(component)
    report["volume_jump_m3"] = remesh_jump(
        a.volumes, state.groups, b.volumes, m if component is None else component
    )
    nodal, density, transfer = channels.transfer(
        (p, t, source, x, c, target),
        state.nodal,
        state.cell_density,
        cfg["max_pairs"],
        fixed_nodes=ids,
        fixed_values=None if state.nodal is None else state.nodal[state.boundary],
    )
    report.update(transfer)
    if component is not None:
        before = channels.inventory(t, state.component, a.volumes, state.nodal, state.cell_density)
        after = channels.inventory(c, component, b.volumes, nodal, density)
        channels.check_inventory(before, after)
        report["components"] = dict(before=before, after=after)
    return State(x, c, m, tags, ids, nodal, density, component), b, report


def _field(value, n):
    if value is None:
        return None
    v = np.asarray(value)
    if (
        v.ndim not in (1, 2)
        or len(v) != n
        or v.size == 0
        or v.dtype.kind not in "iuf"
        or not np.isfinite(v).all()
    ):
        raise ValueError("expected finite scalar or multicolumn history")
    return v.astype(float)


def frames(
    points,
    cells,
    regions,
    tags,
    node_ids,
    displacement_m,
    config,
    *,
    nodal=None,
    cell_density=None,
    fluid_components=1,
    channel_trace=None,
):
    cfg = settings(config)
    p, t, r, labels, ids, d = map(
        np.asarray, (points, cells, regions, tags, node_ids, displacement_m)
    )
    a = analyze(p, t, r, min_mean_ratio=cfg["min_mean_ratio"])
    original = np.unique(a.faces)
    if (
        labels.shape != (len(a.faces),)
        or labels.dtype.kind not in "iu"
        or np.any(labels < 1)
        or len(t) > cfg["max_cells"]
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or not np.isin(ids, original).all()
        or len(np.unique(ids)) != len(ids)
        or d.ndim != 3
        or d.shape[1:] != (len(ids), 3)
        or not len(d)
        or d.dtype.kind not in "iuf"
        or not np.isfinite(d).all()
    ):
        raise ValueError("invalid adaptive motion input")
    domains = split(p, t, r, a, labels)
    component = None
    if type(fluid_components) is not int or fluid_components not in (1, 2):
        raise ValueError("invalid fluid component declaration")
    if fluid_components == 2:
        geom = dict(type="tet_mesh", fluid_components=2)
        if not audit_domains(domains, geometry=geom)["strict_pass"]:
            raise ValueError("inconsistent dual-channel motion topology")
        component = channels.identify(p, t, r, a, labels, 2, trace=channel_trace)
    elif channel_trace is not None:
        raise ValueError("unexpected channel trace in single-channel motion")
    else:
        from .connectivity import tet_components

        if np.any(tet_components(domains[0].cells)):
            raise ValueError(
                "disconnected motion requires an explicit fluid_components declaration"
            )
    state = State(
        p.astype(float),
        t.astype(np.int64),
        r,
        labels,
        original,
        _field(nodal, len(p)),
        _field(cell_density, len(t)),
        component,
    )
    check_intersections(state.points, a.faces, context="initial motion surfaces")
    reference = a.volumes
    mass = channels.mass_reference(
        r if component is None else component, reference, state.cell_density
    )
    remeshes = 0
    for frame, offset in enumerate(d, 1):
        goal = p[original].astype(float)
        goal[np.searchsorted(original, ids)] += offset
        remaining = 1.0
        segments = []
        while remaining > 0:
            start = state.points
            u = np.zeros_like(start)
            u[state.boundary] = goal - start[state.boundary]
            try:
                _extension(
                    start,
                    state.cells,
                    a.volumes,
                    state.boundary,
                    cfg["method"],
                    regions=state.regions,
                )(u)
            except np.linalg.LinAlgError as exc:
                raise ValueError("singular motion extension") from exc
            if not np.isfinite(u).all():
                raise ValueError("nonfinite adaptive displacement")
            for halves in range(cfg["max_halvings"] + 1):
                s = 2.0 ** (-halves)
                x = start + s * u
                if not halves:
                    x[state.boundary] = goal
                min_det = float(segment_minimum(start, x, state.cells, reference)[0].min())
                if min_det < cfg["min_jacobian"]:
                    continue
                try:
                    b = analyze(x, state.cells, state.regions, min_mean_ratio=cfg["min_mean_ratio"])
                    check_intersections(x, b.faces, context="moving boundary")
                except ValueError:
                    continue
                break
            else:
                # An accepted previous frame may sit exactly on its Jacobian
                # floor. Regrid that configuration once before giving up.
                if segments or remeshes >= cfg["max_remeshes"]:
                    raise ValueError(f"motion frame {frame}: no admissible substep")
                state, a, event = _remesh(state, a, cfg)
                reference = a.volumes
                remeshes += 1
                segments.append(dict(frame_fraction=0.0, remesh=event))
                continue
            contact = check_swept(
                start,
                x,
                a.faces,
                f"motion frame {frame}, segment {len(segments) + 1}",
                **cfg["swept_contact"],
            )
            balance = segment_balance(start, x, state.cells, a.volumes, b, state.groups, state.tags)
            density = state.cell_density
            if density is not None:
                ratio = a.volumes / b.volumes
                density = density * ratio.reshape((-1,) + (1,) * (density.ndim - 1))
                if not np.isfinite(density).all():
                    raise ValueError("nonfinite advected density")
            state = State(
                x,
                state.cells,
                state.regions,
                state.tags,
                state.boundary,
                state.nodal,
                density,
                state.component,
            )
            remaining *= 1 - s
            a = b
            segment = dict(
                frame_fraction=1.0 - remaining,
                swept_contact=contact,
                volume_balance=balance,
                min_swept_jacobian=min_det,
                min_mean_ratio=float(b.mean_ratio.min()),
            )
            if remaining:
                if remeshes >= cfg["max_remeshes"]:
                    raise ValueError("adaptive motion remeshing budget exhausted")
                state, a, segment["remesh"] = _remesh(state, a, cfg)
                reference = a.volumes
                remeshes += 1
            segments.append(segment)
        if not np.array_equal(state.points[state.boundary], goal):
            raise ValueError("motion endpoint does not match prescribed boundary")
        event = dict(step=frame, segments=segments, remeshes=remeshes)
        if state.component is not None:
            event["components"] = channels.inventory(
                state.cells, state.component, a.volumes, state.nodal, state.cell_density
            )
        if mass:
            errors = channels.mass_errors(
                mass,
                state.groups,
                a.volumes,
                state.cell_density,
            )
            if state.component is not None:
                event["relative_mass_error"] = errors
        yield state, event


def _load(source, motion):
    previous = (source / "motion.json").is_file() and not (source / "manifest.json").exists()
    mesh = source / "mesh" if previous else source
    source_id = _hash(mesh / "manifest.json")
    motion_id = _hash(motion)
    p, t, r, analysis, tags, _ = _input(mesh)
    with np.load(motion, allow_pickle=False) as data:
        names = {"node_ids", "displacement_m"}
        if len(set(data.files)) != len(data.files) or not names <= set(data.files) <= names | {
            "nodal",
            "cell_density",
        }:
            raise ValueError(
                "motion NPZ requires node_ids, displacement_m and optional material fields"
            )
        values = dict(data)
    report = dict(source_manifest_sha256=source_id, motion_sha256=motion_id)
    count = source_components(mesh)
    if count == 2:
        report["fluid_components"] = values["fluid_components"] = count
    if previous:
        prior = load_json(source / "motion.json")
        state_id = _hash(source / "state.npz")
        if prior["state_sha256"] != state_id or prior["output_manifest_sha256"] != source_id:
            raise ValueError("inconsistent motion continuation state")
        with np.load(source / "state.npz", allow_pickle=False) as z:
            mandatory = {"boundary_nodes", "original_boundary_nodes"}
            if count == 2:
                mandatory.add("boundary_channels")
            if (
                len(set(z.files)) != len(z.files)
                or not mandatory <= set(z.files) <= mandatory | {"nodal", "cell_density"}
                or prior.get("fluid_components", 1) != count
                or not np.array_equal(np.sort(z["boundary_nodes"]), np.unique(analysis.faces))
            ):
                raise ValueError("invalid adaptive continuation trace")
            component = None
            if count == 2:
                values["channel_trace"] = (z["boundary_nodes"], z["boundary_channels"])
                component = channels.identify(
                    p, t, r, analysis, tags, count, trace=values["channel_trace"]
                )
            channels.check_terminal(source, prior, (p, t, r), z, component)
            for key in ("nodal", "cell_density"):
                if key in z:
                    if key in values:
                        raise ValueError("cannot overwrite continuation history")
                    values[key] = z[key]
        report["prior_state_sha256"] = state_id
    return (p, t, r, tags), values, report


def _view(state):
    return channels.frame_view(
        state.points, state.cells, state.regions, state.nodal, state.cell_density, state.component
    )


def _saved(state, original):
    fields = dict(boundary_nodes=state.boundary, original_boundary_nodes=original)
    if state.nodal is not None:
        fields["nodal"] = state.nodal
    if state.cell_density is not None:
        fields["cell_density"] = state.cell_density
    if state.component is not None:
        fields["boundary_channels"] = state.trace()
    return fields


def export(source, motion, controls, out):
    source, motion = Path(source), Path(motion)
    cfg = settings(controls)
    (p, t, r, tags), values, report = _load(source, motion)
    initial = report.copy()
    report.update(settings=cfg, frames=[])
    with staging(out) as root:
        for state, record in frames(p, t, r, tags, config=cfg, **values):
            path = root / f"frame_{record['step']:06d}.vtu"
            view = _view(state)
            view.write(path)
            if not _same_mesh(meshio.read(path), view):
                raise ValueError("adaptive motion frame readback mismatch")
            record.update(file=path.name, sha256=_hash(path))
            report["frames"].append(record)
        a = analyze(state.points, state.cells, state.regions)
        report.update(
            write_tet(
                root,
                state.points,
                state.cells,
                state.regions,
                a,
                state.tags,
                fluid_components=report.get("fluid_components", 1),
            )
        )
        fields = _saved(state, np.unique(analyze(p, t, r).faces))
        np.savez_compressed(root / "state.npz", **fields)
        report["state_sha256"] = _hash(root / "state.npz")
        if _load(source, motion)[2] != initial:
            raise ValueError("mesh or motion input changed")
        _write_json(root / "motion.json", report)
    return report


def verify(source, motion, out):
    root = Path(out)
    saved = load_json(root / "motion.json")
    args, values, record = _load(Path(source), Path(motion))
    cfg = settings(saved["settings"])
    record.update(settings=cfg, frames=[])
    for state, event in frames(*args, config=cfg, **values):
        path = root / f"frame_{event['step']:06d}.vtu"
        if not _same_mesh(meshio.read(path), _view(state)):
            raise ValueError("adaptive motion replay differs")
        event.update(file=path.name, sha256=_hash(path))
        record["frames"].append(event)
    verify_tet(
        root,
        (state.points, state.cells, state.regions, state.tags),
        fluid_components=record.get("fluid_components", 1),
    )
    names = {"state.npz", "motion.json", "mesh", "recipe.json", "mesh.npz"}
    names.update(event["file"] for event in record["frames"])
    if {item.name for item in root.iterdir()} != names or any(
        item.is_symlink() for item in root.iterdir()
    ):
        raise ValueError("unexpected adaptive motion files")
    fields = _saved(state, np.unique(analyze(*args[:3]).faces))
    with np.load(root / "state.npz", allow_pickle=False) as z:
        if (
            len(z.files) != len(fields)
            or set(z.files) != set(fields)
            or any(z[k].dtype != v.dtype or not np.array_equal(z[k], v) for k, v in fields.items())
        ):
            raise ValueError("invalid saved adaptive state")
    record.update(
        state_sha256=_hash(root / "state.npz"),
        input_sha256=_hash(root / "mesh.npz"),
        output_manifest_sha256=_hash(root / "mesh" / "manifest.json"),
    )
    if "swept_contact" not in saved["settings"]:
        # Recompute continuous separation even for older receipts.
        record["settings"].pop("swept_contact")
        for frame in record["frames"]:
            for segment in frame["segments"]:
                segment.pop("swept_contact", None)
                segment.pop("volume_balance", None)
                if "remesh" in segment:
                    segment["remesh"].pop("volume_jump_m3")
    if not _consistent(record, saved):
        raise ValueError("adaptive motion report mismatch")
    return record
