"""Optimize, audit and export a layered EONMesh Hex8 fluid bundle.

All calculations here use mm. Gmsh and VTU point coordinates use metres.
No operation overwrites a source bundle. In particular, a positive lower
bound for the Jacobian is never interpreted as passing the FSI thresholds.
"""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from . import centerline_hex as hx
from . import hex_layers as layers
from . import hex_optimize as opt
from . import hex_quality as quality
from .collision import check_intersections

FILES = ("fluid.msh", "fluid.vtu", "boundaries.vtu")


def read(source):
    """Load and authenticate the three mesh files and recheck the actual elements."""
    source = Path(source)
    record = json.loads((source / "quality.json").read_text(encoding="utf-8"))
    hashes = {name: hx.sha(source / name) for name in FILES}
    if any(hashes[key] != record["sha256"][key] for key in FILES):
        raise ValueError("Hex8 bundle checksum mismatch")
    args = hx.readback(source)
    a = hx.native_check(*args)
    report = hx.metrics(*args, a)
    for key in ("hex8", "quad4", "points", "layer_count", "layer_hex8"):
        if report[key] != record[key]:
            raise ValueError("Inconsistent bundle field " + key)
    if not np.isclose(report["volume_mm3"], record["volume_mm3"], rtol=1.0e-10):
        raise ValueError("Hex8 volume mismatch")
    return args, a, hashes


def collapse(v, c, level, f, m):
    """Collapse complete straight wall columns and retain every core volume."""
    sequence, wall = layers.columns(c, level)
    core = c[level == 0]
    ids = np.unique(core)
    if not len(ids) or not np.isin(sequence[-1], ids).all():
        raise ValueError("Incomplete core")
    remap = np.full(len(v), -1, "i4")
    remap[ids] = np.arange(len(ids))
    faces = remap[f]
    ports = (m != hx.WALL) & (faces >= 0).all(1)
    # The ordering of source core nodes need not follow the wall nodes.
    lo = remap[sequence[-1]]
    inner_wall = lo[np.searchsorted(sequence[0], wall)]
    order = np.argsort(lo)
    start = v[sequence[0]]
    ray = v[sequence[-1]] - start
    radius = hx.norm(ray)
    if (radius < 1.0e-10).any():
        raise ValueError("Degenerate wall column")
    lengths = np.empty((len(sequence) - 1, len(lo)))
    for i, (p, q) in enumerate(zip(sequence[:-1], sequence[1:])):
        edge = v[q] - v[p]
        lengths[i] = hx.norm(edge)
        if hx.norm(edge - ray * (lengths[i] / radius)[:, None]).max() > 1.0e-7:
            raise ValueError("Re-spacing requires straight, monotone columns")
    return (
        (v[ids], remap[core], inner_wall, start[order], faces[ports], m[ports]),
        lengths[:, order],
    )


def normals(points, faces, tags):
    """Planar cap constraints. Require disjoint labelled openings."""
    planes = np.zeros_like(points)
    for tag in np.unique(tags):
        if tag == hx.WALL:
            continue
        idx = np.unique(faces[tags == tag])
        x = points[idx]
        y = x - x.mean(0)
        _, s, axes = np.linalg.svd(y, full_matrices=False)
        if len(s) < 3 or s[1] < 1.0e-10 or abs(y @ axes[-1]).max() > 1.0e-6 or np.any(planes[idx]):
            raise ValueError("Opening is nonplanar, degenerate or overlaps another opening")
        planes[idx] = axes[-1]
    return planes


def _sweep(
    args,
    result,
    sweeps,
    threads,
    guard_fsi,
    guard_each=False,
    align_columns_mm=None,
    size_window=None,
    size_weight=1.0,
    projected=False,
    slide_mm=0.0,
    fixed_wall=None,
):
    points, cells, level, f, m = args
    planes = normals(points, f, m)
    pinned = None
    if slide_mm:
        # fixed_wall follows the sorted core endpoints of the columns.
        seq, _ = layers.columns(cells, level)
        wall = seq[0, np.argsort(seq[-1])]
        pinned = np.zeros(len(points), bool)
        pinned[f[m != hx.WALL]] = True
        if fixed_wall is not None:
            pinned[wall[np.asarray(fixed_wall)]] = True
    x, moves = opt.polish(
        points,
        cells,
        level,
        planes,
        sweeps=sweeps,
        threads=threads,
        guard_fsi=guard_fsi,
        guard_each=guard_each,
        align_columns_mm=align_columns_mm,
        size_window=size_window,
        size_weight=size_weight,
        projected=projected,
        wall_motion_mm=slide_mm,
        pinned=pinned,
    )
    result["local_steps"] = moves.tolist()
    new = x, cells, level, f, m
    if size_window is not None:
        result["protected_sizes_mm"] = vars(size_window)
        result["size_weight"] = float(size_weight)
        result["projected"] = projected
        if slide_mm:
            motion = hx.norm(x[wall] - points[wall])
            result.update(
                moved_wall_nodes=int(np.sum(motion > 1.0e-9)),
                fixed_wall_points=int(np.sum(pinned[wall])),
                wall_motion_mm=hx.summary(motion),
                wall_motion_limit_mm=float(slide_mm),
            )
            if not np.array_equal(x[f[m != hx.WALL]], points[f[m != hx.WALL]]):
                raise ValueError("Projected wall motion changed an opening")
        elif not np.array_equal(points[f[m == hx.WALL]], x[f[m == hx.WALL]]):
            raise ValueError("Size guard moved a fixed wall")
    if align_columns_mm is not None:
        result["alignment_pitch_mm"] = float(align_columns_mm)
    if guard_fsi or guard_each:
        result["individual_criteria_guarded"] = bool(guard_each)
        # The native search is a fast surrogate. Recheck every affected
        # element in double precision with the independent field definitions.
        moved = np.any(points != x, axis=1)
        affected = np.flatnonzero(moved[cells].any(axis=1))
        result["guarded_cells_checked"] = int(len(affected))
        result["guarded_nodes_moved"] = int(moved.sum())
        result["newly_passing_cells"] = 0
        if len(affected):
            # The evaluator requires at least one core element.
            if not np.any(level[affected] == 0):
                affected = np.r_[affected, np.flatnonzero(level == 0)[0]]

            def check(a):
                audit = hx.native_check(*a)[affected]
                values = quality.measure(a[0], cells[affected], audit)
                masks = quality.evaluate(values, level[affected])[1]
                if size_window is not None:
                    masks["physical"] = size_window.guard_flags(
                        a[0],
                        cells[affected],
                        level[affected],
                        audit[:, 1],
                        include_wall=bool(slide_mm),
                    )
                return masks

            old_fields, new_fields = check(args), check(new)
            if guard_each:
                for scope in old_fields:
                    lost_bits = new_fields[scope] & ~old_fields[scope]
                    if np.any(lost_bits):
                        first = np.flatnonzero(lost_bits)[0]
                        raise ValueError(
                            f"Individual {scope} guard lost criteria {int(lost_bits[first]):#x} "
                            f"on cell {int(affected[first])} in the independent quality check"
                        )
            before, after = old_fields["fsi"] == 0, new_fields["fsi"] == 0
            if np.any(before & ~after):
                raise ValueError("FSI guard lost a passing cell in the independent quality check")
            result["newly_passing_cells"] = int((~before & after).sum())
    return new


def improve(
    args,
    design=None,
    *,
    iterations=40,
    threads=1,
    sweeps=0,
    guard_fsi=False,
    guard_each=False,
    align_columns_mm=None,
    verbose=False,
    recovery=80.0,
    memory=3,
    wall_motion_mm=0.0,
    pinned_wall=None,
    strict_layers=False,
    size_window=None,
    size_weight=1.0,
    projected=False,
):
    """Preserve tag topology. Optionally move wall points and re-space all columns.

    With design=None every original height stays fixed. The tangential pitch
    of a fixed wall is measured, not changed. To change the number of surface
    quads use a new section schedule before this optimization. A positive
    wall_motion_mm enables coupled column and surface optimization, preserving
    every cap perimeter. pinned_wall is a boolean mask in sorted wall order.
    guard_fsi protects the cells already passing at the start of the local
    sweeps. With zero iterations and no re-spacing it also preserves input
    connectivity, IDs and the original outer wall exactly.
    guard_each includes guard_fsi and preserves every passing general and
    FSI criterion even on elements that fail a different criterion.
    align_columns_mm selects a final alignment pass with these same guards.
    projected requests standalone local feasible-direction sweeps with
    size constraints. With wall_motion_mm>0 wall nodes move in the
    original tangent planes and columns can tilt. The ports stay fixed.
    """
    core, heights = collapse(*args)
    v, c, w, outer, f, m = core
    ids = np.unique(w)
    if strict_layers and design is None:
        raise ValueError("Strict layer validation requires a design")
    if not np.isfinite(wall_motion_mm) or wall_motion_mm < 0.0:
        raise ValueError("Wall motion must be finite and nonnegative")
    if pinned_wall is not None and (
        np.asarray(pinned_wall).shape != (len(ids),) or np.asarray(pinned_wall).dtype.kind != "b"
    ):
        raise ValueError("Expected a boolean mask in sorted wall order")
    if not isinstance(guard_each, bool):
        raise ValueError("Invalid individual quality guard")
    if not isinstance(projected, bool) or (
        projected
        and (
            size_window is None
            or iterations != 0
            or design is not None
            or align_columns_mm is not None
        )
    ):
        raise ValueError(
            "Projected sweeps need --guard-size and --iterations 0 without re-spacing or alignment"
        )
    if align_columns_mm is not None or size_window is not None:
        guard_each = True
    if guard_each:
        guard_fsi = True
    if guard_fsi and not sweeps:
        raise ValueError("The FSI guard requires one or more local sweeps")
    if guard_fsi and iterations == 0 and design is None and (not wall_motion_mm or projected):
        result = dict(iterations=0, moved_wall_nodes=0, fixed_wall_points=len(ids))
        return _sweep(
            args,
            result,
            sweeps,
            threads,
            True,
            guard_each,
            align_columns_mm,
            size_window,
            size_weight,
            projected,
            wall_motion_mm,
            pinned_wall,
        ), result
    old_depth = heights.sum(0)
    goal = design.depth_mm if design is not None else 0.0
    x, hexes, levels, faces, labels = layers.stack(*core, old_depth[None, :])
    locks = np.full(len(x), -1, "i4")
    locks[len(v) :] = -2
    locks[ids] = np.arange(len(v), len(x))
    planes = normals(x, faces, labels)
    fixed = np.ones(len(ids), dtype=bool)
    if wall_motion_mm:
        from .hex_surface import project_one_ring

        tri = hx.split_quads(np.searchsorted(ids, w))
        normal = hx.vertex_normals(outer, tri)
        fixed = (hx.norm(planes[len(v) :]) > 0.0) | (hx.norm(normal) < 0.99)
        if pinned_wall is not None:
            fixed |= pinned_wall
        mobile = len(v) + np.flatnonzero(~fixed)
        locks[mobile] = -1
        planes[mobile] = normal[~fixed]
    if design:
        ideal = design.first_mm * design.growth ** np.arange(design.layers)
        fractions = (ideal[0] / design.depth_mm, 1.0 - ideal[-1] / design.depth_mm)
    else:
        fractions = (np.median(heights[0] / old_depth), np.median(1.0 - heights[-1] / old_depth))
    y, history = opt.relocate(
        x,
        hexes,
        levels=levels,
        anchors=locks,
        planes=planes,
        iterations=iterations,
        threads=threads,
        threshold=0.78,
        shape=1.35,
        shear=5.0,
        diagonal=5.0,
        angular=2.0,
        barrier=0.24,
        floor=0.25,
        layer_weight=4.0,
        taper=1.0,
        target_mm=goal,
        recovery=recovery if goal else 0.0,
        memory=memory,
        verbose=verbose,
        fsi_weight=80.0,
        focus=0.15,
        angle_weight=0.65,
        wall_motion_mm=wall_motion_mm,
        tangent_mm=design.tangent_mm if design else 0.5,
        pitch_weight=8.0 if wall_motion_mm else 0.0,
        boundary_fractions=fractions,
    )
    if wall_motion_mm:
        candidate = y[len(v) :]
        projected = project_one_ring(outer, tri, candidate)
        projected[fixed] = outer[fixed]
        y[ids] += projected - candidate
        motion = hx.norm(projected - outer)
        if motion.max() > wall_motion_mm + 1.0e-9:
            raise ValueError("Projection exceeded the prescribed wall motion")
        outer = projected
    else:
        motion = np.zeros(len(ids))
    y = y[: len(v)]
    displacement = hx.norm(y - v)
    result = dict(
        iterations=int(history[-1, 0]),
        energy_before=float(history[0, 1]),
        energy_after=float(history[-1, 1]),
        motion_mm=hx.summary(displacement),
        moved_core_nodes=int(np.count_nonzero(displacement > 1.0e-9)),
        fixed_wall_points=int(fixed.sum()),
        moved_wall_nodes=int(np.count_nonzero(motion > 1.0e-9)),
        wall_motion_mm=hx.summary(motion),
    )
    if design is not None:
        radius = hx.norm(y[ids] - outer)
        if strict_layers and np.any(abs(radius - design.depth_mm) > 1.0e-7):
            raise ValueError("Not every column reached the prescribed total height")
        heights = design.heights(radius)
    new = layers.stack(y, c, w, outer, f, m, heights)
    if sweeps:
        new = _sweep(
            new,
            result,
            sweeps,
            threads,
            guard_fsi,
            guard_each,
            align_columns_mm,
            size_window,
            size_weight,
        )
    if strict_layers:
        sizes = layers.sizing(*new[:3], design)
        if any(
            sizes[k] != sizes["columns"]
            for k in ("geometric_columns_1e_7", "equal_first_1e_7_mm", "equal_depth_1e_7_mm")
        ):
            raise ValueError("Final layer spacing differs from the prescribed geometric series")
    return new, result


def analyse(args, design=None, audit=None):
    """Measure the whole mesh, including all six faces per volume."""
    v, c, level, f, m = args
    a = hx.native_check(*args) if audit is None else audit
    report = hx.metrics(*args, a)
    check_intersections(v, hx.split_quads(f).astype("i4"), "Hex8 surface")
    report["boundary_intersection_check"] = "passed"
    if design is not None:
        report["sizing"] = layers.sizing(v, c, level, design)
    values = quality.measure(v, c, a)
    report["criteria"], masks = quality.evaluate(values, level)
    return report, a, values, masks


def write_csv(file, report):
    """Full precision. Row IDs refer to the zero-based VTU cell order."""
    cols = [
        "field",
        "scope",
        "comparison",
        "target",
        "tested",
        "failed",
        "pass_pct",
        "worst",
        "worst_cell",
        "general_target",
        "general_tested",
        "general_failed",
    ]
    with Path(file).open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(cols)
        for key, row in report["criteria"]["metrics"].items():
            a, b = row["fsi"], row["general"]
            out.writerow(
                [
                    key,
                    row["fsi_scope"],
                    row["comparison"],
                    a["limit"],
                    a["n"],
                    a["failed"],
                    a["pass_pct"],
                    row["worst"],
                    row["worst_cell"],
                    b["limit"],
                    b["n"],
                    b["failed"],
                ]
            )


def export(out, args, analysis, *, metadata=None, extra_fields=None, wall_settings=None):
    """Write a complete bundle to a new path only after readback checks."""
    path = Path(out).resolve()
    if path.exists():
        raise ValueError("Choose a new output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    report, a, values, masks = analysis
    v, c, levels, f, m = args
    n_caps = len(set(np.unique(m)) - {hx.WALL})
    if set(np.unique(m)) != {hx.WALL, *(hx.cap_tag(i) for i in range(n_caps))}:
        raise ValueError("Expected consecutive P0, P1, ... cap groups")
    data = {"FSIFailMask": masks["fsi"], "GeneralFailMask": masks["general"]}
    for i, rule in enumerate(quality.RULES):
        if i not in (0, 1, 2):
            data[rule.field] = values[i].astype("f4")
    for k, val in (extra_fields or {}).items():
        if k in data:
            raise ValueError("Duplicate extra quality field " + k)
        data[k] = val
    report = {
        **report,
        "coordinates": "m",
        "cell_order": "VTU zero-based",
        "metadata": metadata or {},
        "fsi_pass": report["criteria"]["fsi_pass"],
    }
    with tempfile.TemporaryDirectory(prefix="hex8_export_", dir=path.parent) as tmp:
        wd = Path(tmp) / "bundle"
        wd.mkdir()
        exported = a.copy()
        exported[:, 0] = values[1]
        data["CornerScaledJacobian"] = a[:, 0].astype("f4")
        import meshio

        boundary = layers.wall_fields(*args)
        wall_data = None
        if wall_settings is not None:
            # Audit the exact coordinates that the SI file reader recovers,
            # including the binary64 mm-to-m and m-to-mm conversion.
            report["settings"] = dict(wall_settings)
            report["wall_spacing"], wall_data = hx._spacing(
                v * 0.001 * 1000, c, levels, f, m, wall_settings
            )
        hx.export(
            wd,
            *args,
            exported,
            range(n_caps),
            extra_cell_data=data,
            extra_boundary_data=boundary,
            wall_data=wall_data,
        )
        stored = meshio.read(wd / "boundaries.vtu").cell_data
        if any(not np.array_equal(stored[k][0], a0) for k, a0 in boundary.items()):
            raise ValueError("Wall fields changed during export")
        write_csv(wd / "quality_13.csv", report)
        report["sha256"] = {name: hx.sha(wd / name) for name in (*FILES, "quality_13.csv")}
        (wd / "quality.json").write_text(
            json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        actual = hx.readback(wd, wall_data=wall_data)
        if not np.allclose(actual[0], v, rtol=0.0, atol=1.0e-9) or any(
            not np.array_equal(x, y) for x, y in zip(actual[1:], args[1:])
        ):
            raise ValueError("Mesh was changed by export")
        checked = hx.metrics(*actual, hx.native_check(*actual))
        if not np.isclose(checked["volume_mm3"], report["volume_mm3"], rtol=1.0e-10) or checked[
            "hex8"
        ] != len(c):
            raise ValueError("Reimported volume check failed")
        wd.rename(path)
    return report


def optimize_bundle(source, out, design=None, **options):
    if Path(out).exists():
        raise ValueError("Choose a new output directory")
    args, a, hashes = read(source)
    new, movement = improve(args, design, **options)
    before = hx.metrics(*args, a)
    metadata = dict(source_sha256=hashes, initial=before, optimization=movement)
    extra = {}
    if new[1] is args[1]:
        # Guard-only mode preserves the exact input IDs, even when cells
        # were shuffled. Never propagate cell labels across a new topology.
        import meshio

        record = json.loads((Path(source) / "quality.json").read_text(encoding="utf-8"))
        target = record.get("sizing", {}).get("target", {})
        keys = ("first_mm", "tangent_mm", "growth", "layers")
        if design is None and all(k in target for k in keys):
            design = layers.LayerDesign(**{k: target[k] for k in keys})
        zone = meshio.read(Path(source) / "fluid.vtu").cell_data.get("ZoneID")
        if zone is not None:
            if len(zone) != 1 or zone[0].shape != (len(args[1]),):
                raise ValueError("Invalid ZoneID field")
            extra["ZoneID"] = zone[0]
            if "zones" in record.get("metadata", {}):
                metadata["zones"] = record["metadata"]["zones"]
    if options.get("projected"):
        from .hex_advanced import inspect

        analysis = inspect(new, design)
    else:
        analysis = analyse(new, design)
    if options.get("size_window") is not None:
        analysis[0]["size_window"] = options["size_window"].evaluate(new, analysis[1])
    return export(out, new, analysis, metadata=metadata, extra_fields=extra)
