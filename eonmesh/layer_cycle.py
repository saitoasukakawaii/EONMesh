"""Dynamic whole-stack insertion and removal on prescribed ALE motion.

Change topology in the current geometry only after moving the previous stack
and testing its swept Tet4 Jacobians. Restrict intersection transport to the
stack. Core and solid nodes need no interpolation across a layer count change.
"""

from pathlib import Path

import numpy as np

from . import channel_transfer as channels
from . import layer_insertion, prisms, tet_mesh
from .ale_motion import METHODS, _extension, segment_minimum
from .ale_regrid import _field
from .domains import label_faces
from .layers import fractions
from .partition import _load
from .quality import analyze
from .schema import SCALES, keys, load_json, number
from .swept_contact import check_swept
from .swept_contact import settings as contact_limits
from .swept_volume import remesh_jump, segment_balance


def settings(raw):
    keys(
        raw,
        ("target_first_m",),
        (
            "swept_contact",
            "max_layers",
            "min_layers",
            "min_jacobian",
            "split_above",
            "merge_below",
            "max_pairs",
            "method",
            "min_mean_ratio",
        ),
    )
    opt = dict(
        max_layers=32,
        min_layers=1,
        min_jacobian=0.1,
        split_above=1.25,
        merge_below=0.75,
        max_pairs=1000000,
        method="diffusion",
        min_mean_ratio=0.0,
    )
    opt.update(raw)
    opt["swept_contact"] = contact_limits(raw.get("swept_contact", {}))
    for name in ("target_first_m", "min_jacobian", "split_above", "merge_below", "min_mean_ratio"):
        opt[name] = number(opt[name], name, positive=name != "min_mean_ratio")
    if (
        opt["method"] not in METHODS
        or any(type(opt[k]) is not int for k in ("min_layers", "max_layers", "max_pairs"))
        or not 1 <= opt["min_layers"] <= opt["max_layers"] <= 1000
        or not 1 <= opt["max_pairs"] <= 100000000
        or opt["min_jacobian"] > 1
        or not 0 <= opt["min_mean_ratio"] <= 1
        or not opt["merge_below"] < 1 < opt["split_above"]
    ):
        raise ValueError("invalid dynamic layer controls")
    return opt


def _choose(count, h, growth, cfg):
    """Do not alternate between two counts if no integer meets the entire band."""

    def ratio(n):
        return float(h * fractions(n, growth)[1] / cfg["target_first_m"])

    initial = ratio(count)
    if cfg["merge_below"] <= initial <= cfg["split_above"]:
        return count, initial
    step = 1 if initial > cfg["split_above"] else -1
    while cfg["min_layers"] <= count + step <= cfg["max_layers"]:
        new = ratio(count + step)
        if abs(np.log(new)) >= abs(np.log(ratio(count))):
            break
        count += step
        if cfg["merge_below"] <= new <= cfg["split_above"]:
            break
    return count, ratio(count)


def _transfer(old, new, m, fixed, nodal, density, max_pairs, *, groups=None):
    x, t, r = old[:3]
    y, u, s = new[:3]
    if (
        not np.array_equal(t[:m], u[:m])
        or not np.array_equal(x[:fixed], y[:fixed])
        or not np.array_equal(r[:m], s[:m])
    ):
        raise ValueError("dynamic layer change affected core or solid")
    info = {}
    if nodal is None and density is None:
        return None, None, info
    a, idx = np.unique(t[m:], return_inverse=True)
    b, jdx = np.unique(u[m:], return_inverse=True)
    source, target = (r, s) if groups is None else groups
    args = (x[a], idx.reshape(-1, 4), source[m:], y[b], jdx.reshape(-1, 4), target[m:])
    ids = np.flatnonzero(b < fixed)
    moved, mass, info = channels.transfer(
        args,
        None if nodal is None else nodal[a],
        None if density is None else density[m:],
        max_pairs,
        fixed_nodes=ids,
        fixed_values=None if nodal is None else nodal[b[ids]],
    )
    if nodal is not None:
        v = np.empty((len(y), *nodal.shape[1:]))
        v[:fixed] = nodal[:fixed]
        v[b] = moved
        nodal = v
    if density is not None:
        density = np.concatenate((density[:m], mass))
    return nodal, density, info


def _input(source, path, history):
    loaded = _load(source)
    recipe = load_json(source / "recipe.json")
    geom = recipe["geometry"]
    if geom["type"] != "tet_mesh" or "boundary_layer" not in geom:
        raise ValueError("dynamic layers require an insert-layers bundle")
    policy = geom["boundary_layer"]
    if isinstance(policy["thickness"], dict) or "clearance_guard" in policy:
        raise ValueError("dynamic layers require one prescribed wall thickness per frame")
    scale = SCALES[recipe["units"]]
    core = layer_insertion.BEFORE
    pre = dict(type="tet_mesh", path=core, fluid_components=geom.get("fluid_components", 1))
    p, t, r, boundary = tet_mesh.generate(pre, 1.0, source / core)
    with np.load(path, allow_pickle=False) as data:
        names = set(data.files)
        allowed = {"thickness_m", "node_ids", "displacement_m", "nodal", "cell_density"}
        if len(names) != len(data.files) or not {"thickness_m"} <= names <= allowed:
            raise ValueError("invalid dynamic motion fields")
        h = data["thickness_m"]
        if (
            h.ndim != 1
            or not len(h)
            or h.dtype.kind not in "iuf"
            or not np.isfinite(h).all()
            or h.min() <= 0
        ):
            raise ValueError("expected positive thickness_m for each frame")
        d = data.get("displacement_m", np.zeros((len(h), 0, 3)))
        ids = data.get("node_ids", np.empty(0, dtype=int))
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(ids)
            or d.shape != (len(h), len(ids), 3)
            or d.dtype.kind not in "iuf"
            or not np.isfinite(d).all()
            or ("node_ids" in names) != ("displacement_m" in names)
        ):
            raise ValueError("invalid dynamic boundary motion")
        if set(history) & names:
            raise ValueError("cannot replace dynamic continuation history")
        nodal = _field(data.get("nodal", history.get("nodal")), len(loaded[0]))
        density = _field(data.get("cell_density", history.get("cell_density")), len(loaded[1]))
    return (p, t, r, boundary), scale, loaded, recipe, h, d, ids, nodal, density


def frames(source, path, cfg, *, history=None, continuation=None):
    (p, t, r, boundary), scale, loaded, recipe, h, d, ids, nodal, density = _input(
        source, path, history or {}
    )
    geom = recipe["geometry"]
    policy = geom["boundary_layer"]
    opts = geom.get("insertion", {})
    count, growth = policy["layers"], policy.get("growth", 1.0)
    if not cfg["min_layers"] <= count <= cfg["max_layers"]:
        raise ValueError("initial layer count outside permitted interval")
    a = analyze(p, t, r)
    traces = np.unique(a.faces)
    if not np.isin(ids, traces).all():
        raise ValueError("motion IDs must lie on the pre-insertion skin or interface")
    extend = _extension(p, t, a.volumes, traces, cfg["method"], regions=r)
    prev, cells, regions, base = loaded[:4]
    trace = None
    groups = regions
    if geom.get("fluid_components", 1) == 2:
        known = (history or {}).get("boundary_channels")
        anchors = None if known is None else (traces, known)
        core = channels.identify(p, t, r, a, label_faces(a, boundary), 2, trace=anchors)
        trace = (traces, channels.trace_channels(t, core, len(p), traces))
        groups = channels.identify(prev, cells, regions, base, loaded[4], 2, trace=trace)
    elif "boundary_channels" in (history or {}):
        raise ValueError("unexpected dynamic channel trace")
    if continuation is not None:
        channels.check_terminal(
            *continuation, (prev, cells, regions), history, groups if trace is not None else None
        )
    initial = channels.mass_reference(groups, base.volumes, density)
    old_core = p
    for step, (height, offset) in enumerate(zip(h, d, strict=True), 1):
        u = np.zeros_like(p)
        u[ids] = offset / scale
        extend(u)
        current = p + u
        if segment_minimum(old_core, current, t, a.volumes)[0].min() < cfg["min_jacobian"]:
            raise ValueError("pre-insertion core motion failed swept Jacobian")
        core_contact = check_swept(
            old_core, current, a.faces, f"dynamic core step {step}", **cfg["swept_contact"]
        )
        old_core = current

        def make(n):
            return layer_insertion.insert(
                current,
                t,
                r,
                boundary,
                dict(policy, layers=n, thickness=float(height / scale)),
                opts,
                scale,
                fluid_components=geom.get("fluid_components", 1),
            )

        moved = make(count)
        x, c, s = moved[:3]
        if not np.array_equal(c, cells) or not np.array_equal(s, regions):
            raise ValueError("dynamic layers changed before the topology event")
        jac = float(segment_minimum(prev, x, c, base.volumes)[0].min())
        if jac < cfg["min_jacobian"]:
            raise ValueError("moving layer stack failed swept Jacobian")
        stack_contact = check_swept(
            prev, x, base.faces, f"moving layers step {step}", **cfg["swept_contact"]
        )
        middle = analyze(x, c, s, min_mean_ratio=cfg["min_mean_ratio"])
        balance = segment_balance(
            prev, x, c, base.volumes, middle, groups, label_faces(middle, moved[3])
        )
        if density is not None:
            density = density * (base.volumes / middle.volumes).reshape(
                (-1,) + (1,) * (density.ndim - 1)
            )
        new, ratio = _choose(count, float(height), growth, cfg)
        event = {}
        state = moved
        if new != count:
            from .hybrid import _wedge_metrics

            _wedge_metrics(x, moved[4]["wedges"])
            state = make(new)
            fixed = len(p) + state[-1]["wall_nodes"]
        y, cells, regions, ext, layout, stats = state
        base = analyze(y, cells, regions, min_mean_ratio=cfg["min_mean_ratio"])
        labels = label_faces(base, ext)
        if new != count:
            old_groups = groups
            pair = None
            if trace is not None:
                fresh = channels.identify(y, cells, regions, base, labels, 2, trace=trace)
                if not np.array_equal(groups[: len(t)], fresh[: len(t)]):
                    raise ValueError("layer count change reassigned core cells")
                pair = (channels.masks(groups), channels.masks(fresh))
                before = channels.inventory(c, groups, middle.volumes, nodal, density)
                groups = fresh
            else:
                groups = regions
            nodal, density, event = _transfer(
                moved, state, len(t), fixed, nodal, density, cfg["max_pairs"], groups=pair
            )
            event["volume_jump_m3"] = remesh_jump(middle.volumes, old_groups, base.volumes, groups)
            if trace is not None:
                after = channels.inventory(cells, groups, base.volumes, nodal, density)
                channels.check_inventory(before, after)
                event["components"] = dict(before=before, after=after)
        new_geom = dict(
            geom, boundary_layer=dict(policy, thickness=float(height / scale), layers=new)
        )
        solution = dict(recipe, geometry=new_geom)
        _, _, quality = prisms.reconstruct(
            y,
            cells,
            regions,
            base,
            labels,
            new_geom,
            layout["wedges"],
            layout["tetra_ids"],
            scale=scale,
        )
        errors = channels.mass_errors(initial, groups, base.volumes, density) if initial else {}
        mass_err = max(errors.values(), default=None)
        row = dict(
            step=step,
            before=count,
            after=new,
            min_swept_jacobian=jac,
            swept_contact=dict(pre_insertion=core_contact, stack=stack_contact),
            volume_balance=balance,
            min_mean_ratio=float(base.mean_ratio.min()),
            thickness_m=float(height),
            first_height_ratio=ratio,
            within_band=bool(cfg["merge_below"] <= ratio <= cfg["split_above"]),
            transfer=event,
            relative_mass_error=mass_err,
            min_wedge_jacobian_m3=quality["min_wedge_jacobian_m3"],
            wedges=len(layout["wedges"]),
            tetrahedra=len(cells),
            motion_method=stats["method"],
        )
        fields = {k: v for k, v in (("nodal", nodal), ("cell_density", density)) if v is not None}
        if trace is not None:
            row["components"] = channels.inventory(cells, groups, base.volumes, nodal, density)
            row["component_mass_error"] = errors
            fields["boundary_channels"] = trace[1]
        prev = y
        count = new
        mesh = channels.frame_view(
            y, cells, regions, nodal, density, groups if trace is not None else None
        )
        yield row, mesh, fields, solution, current


def _run(source, path, cfg, dest, *, write, legacy=False):
    from .bundle import build
    from .bundle_io import _consistent, _hash, _read, _write_json
    from .partition import _same_mesh

    mesh = source
    history = {}
    prior = None
    continuation = None
    if (source / "cycle.json").exists():
        mesh = source / "mesh"
        saved = load_json(source / "cycle.json")
        prior = _hash(source / "cycle.json")
        continuation = source, saved
        if saved.get("mesh_sha256") != _hash(mesh / "manifest.json") or saved.get(
            "state_sha256"
        ) != _hash(source / "state.npz"):
            raise ValueError("dynamic continuation mesh or state differs")
        with np.load(source / "state.npz", allow_pickle=False) as data:
            if len(data.files) != len(set(data.files)):
                raise ValueError("duplicate continuation fields")
            history = dict(data)
        if set(history) - {"nodal", "cell_density", "boundary_channels"} or (
            saved.get("fluid_components", 1) == 2
        ) != ("boundary_channels" in history):
            raise ValueError("invalid dynamic continuation history")
    source_digest = _hash(mesh / "manifest.json")
    motion_digest = _hash(path)
    details = dict(
        format=1,
        source_manifest_sha256=source_digest,
        prior_sha256=prior,
        motion_sha256=motion_digest,
        settings=cfg,
        frames=[],
    )
    count = load_json(mesh / "recipe.json")["geometry"].get("fluid_components", 1)
    if continuation is not None and saved.get("fluid_components", 1) != count:
        raise ValueError("dynamic channel count changed across continuation")
    if count == 2:
        details["fluid_components"] = 2
    names = {"cycle.json", "state.npz", "mesh"}
    for row, v, fields, recipe, core in frames(
        mesh, path, cfg, history=history, continuation=continuation
    ):
        filename = f"frame_{row['step']:06d}.vtu"
        names.add(filename)
        frame = dest / filename
        if write:
            v.write(frame)
        if not _same_mesh(_read(frame), v):
            raise ValueError("dynamic frame mesh or fields differ")
        row["sha256"] = _hash(frame)
        details["frames"].append(row)

    destmesh = dest / "mesh"
    source_core = mesh / layer_insertion.BEFORE
    recipe["geometry"]["path"] = layer_insertion.BEFORE
    with np.load(source_core, allow_pickle=False) as data:
        raw = dict(data, points=core)
    if write:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            origin = Path(tmp)
            np.savez_compressed(origin / layer_insertion.BEFORE, **raw)
            _write_json(origin / "recipe.json", recipe)
            build(origin / "recipe.json", destmesh)
        np.savez_compressed(dest / "state.npz", **fields)
    with np.load(destmesh / layer_insertion.BEFORE, allow_pickle=False) as data:
        if set(data.files) != set(raw) or any(
            not np.array_equal(data[k], x) for k, x in raw.items()
        ):
            raise ValueError("terminal dynamic core differs")
    with np.load(dest / "state.npz", allow_pickle=False) as data:
        if set(data.files) != set(fields) or any(
            not np.array_equal(data[k], x) for k, x in fields.items()
        ):
            raise ValueError("terminal dynamic fields differ")
    p, t, r, *_ = _load(destmesh)
    if (
        not np.array_equal(p, v.points)
        or not np.array_equal(t, v.cells[0].data)
        or not np.array_equal(r, v.cell_data["RegionID"][0])
        or load_json(destmesh / "recipe.json") != recipe
    ):
        raise ValueError("terminal dynamic mesh differs")
    if motion_digest != _hash(path) or source_digest != _hash(mesh / "manifest.json"):
        raise ValueError("dynamic layer inputs changed")
    details.update(
        state_sha256=_hash(dest / "state.npz"),
        mesh_sha256=_hash(destmesh / "manifest.json"),
        changes=sum(int(f["before"] != f["after"]) for f in details["frames"]),
    )
    if legacy:
        details["settings"].pop("swept_contact")
        for row in details["frames"]:
            row.pop("swept_contact")
            row.pop("volume_balance")
            row["transfer"].pop("volume_jump_m3", None)
    if write:
        _write_json(dest / "cycle.json", details)
    if (
        {p.name for p in dest.iterdir()} != names
        or any(p.is_symlink() for p in dest.iterdir())
        or not _consistent(load_json(dest / "cycle.json"), details)
    ):
        raise ValueError("dynamic layer cycle archive differs")
    return details


def export(source, motion, options, destination):
    from .derived import staging

    with staging(destination) as dest:
        return _run(Path(source), Path(motion), settings(options), dest, write=True)


def verify(source, motion, destination):
    dest = Path(destination)
    cfg = load_json(dest / "cycle.json")["settings"]
    return _run(
        Path(source),
        Path(motion),
        settings(cfg),
        dest,
        write=False,
        legacy="swept_contact" not in cfg,
    )
