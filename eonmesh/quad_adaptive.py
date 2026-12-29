"""Conforming columns on a freshly advanced split or locally stopped prism front.

Only two full adjacent prisms with identical paths on their shared edge can
participate in pairing. Taper cones, gap cells and stopped stacks keep their
original sides. The Tet4 core is refilled per channel against the new front.
"""

from dataclasses import replace

import meshio
import numpy as np

from . import adaptive_front, quad_columns, quad_surface, wall_spacing
from .channel_transfer import identify, trace_channels
from .collision import check_intersections
from .domains import label_faces, split
from .quality import _metrics, analyze
from .schema import FLUID, SOLID, WALL, keys, number
from .surface import fill_core, validate_core
from .surface_layers import settings as layer_settings
from .swept_volume import remesh_jump
from .topology import audit_domains


def settings(options):
    keys(
        options,
        ("boundary_layer", "refill"),
        (
            "front_style",
            "pairing",
            "min_subquad_quality",
            "max_cells",
            "preserve_wall",
            "min_transition_ratio",
            "tet_companion",
        ),
    )
    policy, refill = options["boundary_layer"], options["refill"]
    layer_settings(policy)
    if "adaptive_front" not in policy or policy["layers"] < 4:
        raise ValueError("refill requires adaptive_front and at least four design layers")
    if options.get("preserve_wall", True) is not True:
        raise ValueError("adaptive layers preserve the triangular source wall")
    style = options.get("front_style", "pair")
    if style == "pair" and "min_subquad_quality" not in options:
        mode = dict(pairing=quad_surface.settings(options.get("pairing", {})))
    elif style == "subdivide" and "pairing" not in options:
        minimum = number(
            options.get("min_subquad_quality", 0.0), "min_subquad_quality", positive=False
        )
        if not 0 <= minimum <= 1:
            raise ValueError("invalid adaptive subquad quality")
        mode = dict(min_subquad_quality=minimum)
    else:
        raise ValueError("choose adaptive pair or subdivide with matching controls")
    keys(
        refill,
        (),
        (
            "max_volume_m3",
            "min_core_quality",
            "min_layer_quality",
            "min_mixed_tet_ratio",
            "max_cells",
            "tip_angles_deg",
        ),
    )
    controls = dict(min_core_quality=0.0, min_layer_quality=0.0, max_cells=2_000_000)
    controls.update(refill)
    if "max_volume_m3" in controls:
        number(controls["max_volume_m3"], "max_volume_m3")
    for key in ("min_core_quality", "min_layer_quality", "min_mixed_tet_ratio"):
        if not 0 <= number(controls.get(key, 0.0), key, positive=False) < 1:
            raise ValueError("invalid refill quality floor " + key)
    if "tip_angles_deg" in controls:
        angles = controls["tip_angles_deg"]
        front = policy["adaptive_front"]
        if (
            not isinstance(angles, list)
            or not 1 <= len(angles) <= 8
            or not all(number(v, "tip angle") < 90 for v in angles)
            or len(set(angles)) != len(angles)
            or "tip_angle_deg" in front
            or front.get("split_above_deg", 180) >= 180
        ):
            raise ValueError("provide one to eight distinct tip angles with crease splitting")
    limit = options.get("max_cells", 200000)
    companion = options.get("tet_companion", True)
    ratio = number(options.get("min_transition_ratio", 0.0), "min_transition_ratio", positive=False)
    if (
        type(limit) is not int
        or not 1 <= limit <= 500000
        or not 0 <= ratio <= 1
        or type(companion) is not bool
        or type(controls["max_cells"]) is not int
        or not 1 <= controls["max_cells"] <= 10_000_000
    ):
        raise ValueError("invalid adaptive column budget or transition limit")
    return dict(
        front_style=style,
        preserve_wall=True,
        **mode,
        boundary_layer=policy,
        refill=controls,
        max_cells=limit,
        min_transition_ratio=ratio,
        tet_companion=companion,
    )


def _spacing(layer, policy, labels, source_nodes, wall_ids):
    faces = layer.rings[0][layer.columns]
    growth = policy.get("growth", 1.0)
    limits = policy.get("wall_spacing", {})
    p = layer.xyz
    row, fields = wall_spacing.audit_front(p * 1000, faces, layer, 1.0, growth, limits)
    if len(np.unique(labels)) > 1:
        row["by_channel"] = {}
        for k in np.unique(labels):
            mask = labels == k
            part = replace(
                layer,
                heights=layer.heights[mask],
                first=layer.first[mask],
                columns=layer.columns[mask],
            )
            try:
                item, _ = wall_spacing.audit_front(p * 1000, faces[mask], part, 1.0, growth, limits)
            except ValueError as exc:
                raise ValueError(f"channel {k} spacing: {exc}") from exc
            full = np.all(part.heights == policy["layers"], axis=1)
            item["full_layer_coverage"] = float(full.mean())
            if full.mean() < policy["adaptive_front"].get("min_full_coverage", 0):
                raise ValueError(f"channel {k} full-layer coverage below limit")
            row["by_channel"][str(k)] = item
    height = row["layers"][0]["normal_height_mm"]
    ratios = [layer["growth"] for layer in row["layers"][1:]]
    row.update(
        min_first_normal_m=height["min"] / 1000,
        max_first_normal_m=height["max"] / 1000,
        min_growth=min((v["min"] for v in ratios), default=None),
        max_growth=max((v["max"] for v in ratios), default=None),
        max_angle_deg=float(fields["MaxColumnAngle_deg"].max()),
    )
    ids = np.unique(faces)
    design = np.zeros(len(p))
    design[faces] = layer.first * 1000
    if not np.array_equal(design[faces], layer.first * 1000):
        raise ValueError("split sectors have different first-height targets")
    fields.update(Component=labels, WallTriangle=np.arange(len(faces)), SourceBoundary=wall_ids)
    footprint = meshio.Mesh(
        p[ids],
        [("triangle", np.searchsorted(ids, faces))],
        point_data={
            "GlobalNodeID": ids,
            "SourceNodeID": source_nodes[ids],
            "DesignFirst_mm": design[ids],
        },
        cell_data={k: [v] for k, v in fields.items()},
    )
    return row, footprint


def _advance(source, cfg, labels, source_nodes, wall_ids, angle):
    policy = cfg["boundary_layer"]
    if angle is not None:
        front = dict(policy["adaptive_front"], tip_angle_deg=angle)
        policy = dict(policy, adaptive_front=front)
    layer = adaptive_front.advance(*source, policy, 1.0)
    if len(layer.cells) > cfg["refill"]["max_cells"]:
        raise ValueError("layer Tet4 budget exceeded")
    spacing, footprint = _spacing(layer, policy, labels, source_nodes, wall_ids)
    quality = float(_metrics(layer.xyz, layer.cells)[1].min())
    if quality < cfg["refill"]["min_layer_quality"]:
        raise ValueError("adaptive layer Tet4 quality below limit")
    layer.report["min_layer_quality"] = quality
    return layer, spacing, footprint


def _limit_volume(points, cells, limit, available):
    """Enforce the requested core volume without subdividing any existing face.

    TetGen can leave oversized tetrahedra against a constrained front. Each
    interior centroid yields four children, retaining the parent's outward
    faces and orientation. Check the actual children and the final budget.
    """
    splits = 0
    while True:
        over = _metrics(points, cells)[0] > limit * (1 + 1e-12)
        if not over.any():
            return points, cells, splits
        n = int(over.sum())
        if len(cells) + 3 * n > available:
            raise ValueError("enforcing max_volume_m3 exceeds core Tet4 budget")
        parent = cells[over]
        child = np.repeat(parent[:, None, :], 4, axis=1)
        idx = np.arange(4)
        child[:, idx, idx] = (len(points) + np.arange(n))[:, None]
        points = np.vstack((points, points[parent].mean(axis=1)))
        cells = np.vstack((cells[~over], child.reshape(-1, 4)))
        splits += n


def _refill(layer, trace, volumes, domains, controls, available):
    """Fill disjoint PLCs separately. Local TetGen coordinates have unit extent."""
    owner = np.zeros(len(layer.xyz), dtype=int)
    owner[: len(trace)] = trace
    owner[layer.rings] = trace[layer.rings[0]]
    _, (x, faces, marks) = layer.plc()
    channel = owner[layer.front]
    if not np.all(channel == channel[:, :1]) or np.any(channel <= 0):
        raise ValueError("mixed channels on adaptive core front")
    parts, cells, reports = [x], [], {}
    for k in np.unique(channel):
        keep = channel[:, 0] == k
        sub, inv = np.unique(faces[keep], return_inverse=True)
        p, f, tags = x[sub], inv.reshape(-1, 3), marks[keep]
        size = np.ptp(p, axis=0).max()
        unit = (p - p[0]) / size
        limit = controls.get("max_volume_m3", float(volumes[domains == k].max()))
        a, b, c = unit[f.T]
        volume = float(np.sum(a * np.cross(b, c)) * size**3 / 6)
        if volume <= 0 or volume / limit > available:
            raise ValueError("adaptive core volume exceeds Tet4 budget")
        fill = fill_core(unit, f, tags, dict(max_volume=float(limit / size**3)))
        _, _, fixed = validate_core(unit, f, tags, fill)
        xyz, tets = fill[:2]
        splits = 0
        if "max_volume_m3" in controls:
            xyz, tets, splits = _limit_volume(xyz, tets, limit / size**3, available)
        available -= len(tets)
        if available < 0:
            raise ValueError("adaptive core exceeds Tet4 budget")
        mapping = np.full(len(xyz), -1, dtype=np.int64)
        mapping[fixed] = sub
        extra = mapping < 0
        mapping[extra] = sum(map(len, parts)) + np.arange(extra.sum())
        parts.append(xyz[extra] * size + p[0])
        cells.append(mapping[tets])
        reports[str(k)] = dict(
            tetrahedra=len(tets), max_volume_m3=limit, volume_m3=volume, volume_splits=splits
        )
    return (np.vstack(parts), np.vstack(cells), faces, marks), reports


def _geometry(old, channels, cfg, angle):
    """Retain all solid nodes and wall triangles, with an explicit old-to-new map."""
    p, t, r, a, tags, _ = old
    geometry = dict(type="tet_mesh", fluid_components=channels)
    if not audit_domains(split(*old[:5]), geometry=geometry)["strict_pass"]:
        raise ValueError("refill requires strict source topology")
    check_intersections(p, a.faces, "refill source")
    domains = identify(p, t, r, a, tags, channels)
    skin = r[a.owners] == FLUID
    wall_ids = np.flatnonzero(tags == WALL)
    labels = domains[a.owners[wall_ids]]
    nodes, inv = np.unique(a.faces[skin], return_inverse=True)
    source = (p[nodes], inv.reshape(-1, 3), tags[skin])
    trace = trace_channels(t, domains, len(p), nodes)
    controls = cfg["refill"]
    solids = t[r == SOLID]
    available = controls["max_cells"] - len(solids)
    if available <= 0 or len(wall_ids) > min(cfg["max_cells"], available):
        raise ValueError("insufficient budget for adaptive wall")
    layer, spacing, footprint = _advance(source, cfg, labels, nodes, wall_ids, angle)
    fill, reports = _refill(
        layer, trace, a.volumes, domains, controls, available - len(layer.cells)
    )
    x, c, f, codes, _ = adaptive_front.assemble(source, layer, fill)
    outside = {
        tuple(sorted(face)): int(code)
        for face, code in zip(f, codes, strict=True)
        if not len(solids) or code != WALL
    }
    mapping = np.full(len(p), -1, dtype=int)
    mapping[nodes] = np.arange(len(nodes))
    if len(solids):
        fixed = np.unique(solids)
        other = fixed[mapping[fixed] < 0]
        mapping[other] = len(x) + np.arange(len(other))
        x = np.vstack((x, p[other]))
        if not np.array_equal(p[fixed], x[mapping[fixed]]):
            raise ValueError("refill displaced the retained solid")
        for i in np.flatnonzero(~skin):
            outside[tuple(sorted(mapping[a.faces[i]]))] = int(tags[i])
    wall = layer.rings[0][layer.columns]
    if not np.array_equal(nodes[wall], a.faces[wall_ids]) or not np.array_equal(
        x[wall], p[nodes[wall]]
    ):
        raise ValueError("adaptive wall triangle or coordinate changed")
    c = np.vstack([c, mapping[solids]])
    regions = np.full(len(c), FLUID)
    regions[len(c) - len(solids) :] = SOLID
    b = analyze(x, c, regions)
    marks = label_faces(b, outside)
    if not audit_domains(split(x, c, regions, b, marks), geometry=geometry)["strict_pass"]:
        raise ValueError("adaptive front changed the physical topology")
    check_intersections(x, b.faces, "refilled boundary")
    anchors = (np.arange(len(nodes)), trace) if channels > 1 else None
    groups = identify(x, c, regions, b, marks, channels, trace=anchors)
    delta = remesh_jump(a.volumes, domains, b.volumes, groups)
    core = slice(len(layer.cells), len(c) - len(solids))
    quality = float(b.mean_ratio[core].min())
    if quality < controls["min_core_quality"]:
        raise ValueError("refilled Tet4 core quality below limit")
    for key, report in reports.items():
        inside = groups[core] == int(key)
        if int(inside.sum()) != report["tetrahedra"]:
            raise ValueError("core channel cell count changed during assembly")
        actual = b.volumes[core][inside]
        report.update(
            actual_max_volume_m3=float(actual.max()),
            above_target=int((actual > report["max_volume_m3"] * (1 + 1e-12)).sum()),
            min_core_quality=float(b.mean_ratio[core][inside].min()),
        )
        if "max_volume_m3" in controls and report["above_target"]:
            raise ValueError("refilled core exceeds max_volume_m3 in physical coordinates")
    info = dict(
        method="tetgen",
        min_core_quality=quality,
        volume_jump_m3=delta,
        retained_solid_cells=len(solids),
        tetrahedra=len(c),
        channels=reports,
    )
    return (x, c, regions, b, marks), layer, spacing, footprint, mapping, info, domains, groups


def _stack(layer):
    """Locate actual complete prism columns by their six node IDs, even at a crease."""
    rings = layer.rings[::-1, layer.columns]
    stack = np.concatenate((rings[:-1], rings[1:]), axis=2)
    # Stored wedges run wall to core. The crease cap can replace some
    # prisms by cones, so locate survivors by all six vertex identities.
    moving = np.all(stack[:, :, :3] != stack[:, :, 3:], axis=2)
    ids = np.flatnonzero(moving[::-1].ravel())
    paths = np.full(moving.shape, -1, dtype=np.int64)
    expected = stack[::-1].reshape(-1, 6)[ids]
    if len(expected) != len(layer.wedges):
        index = np.lexsort(expected.T[::-1])
        dtype = np.dtype([(f"i{k}", expected.dtype) for k in range(6)])
        keys = np.ascontiguousarray(expected[index]).view(dtype).ravel()
        target = np.ascontiguousarray(layer.wedges, dtype=expected.dtype).view(dtype).ravel()
        hit = np.searchsorted(keys, target)
        if np.any(hit >= len(keys)) or len(np.unique(hit)) != len(hit):
            raise ValueError("missing or duplicate prism path")
        ids = ids[index[hit]]
    k, parent = np.divmod(ids, len(layer.columns))
    k = len(stack) - 1 - k
    if not np.array_equal(stack[k, parent], layer.wedges):
        raise ValueError("adaptive prism vertex identities differ")
    paths[k, parent] = np.arange(len(ids))
    return stack, paths


def _candidates(old, layer, paths, cfg, labels):
    """Screen pairings on original global edges and on every actual sector."""
    p, _, _, a, tags, _ = old
    wall = a.faces[tags == WALL]
    trial, count = quad_surface.candidates(p, wall, cfg["pairing"])
    possible = np.all(paths >= 0, axis=0)
    complete = np.all(possible[trial.faces], axis=1)
    # Each candidate has six wall corners but only four column paths if its
    # shared edge does not cross a split. At a split the wall ID alone aliases
    # columns from the two independent sectors.
    pairs = trial.faces[complete]
    corners = wall[pairs].reshape(-1, 6)
    traces = layer.columns[pairs].reshape(-1, 6)
    match = corners[:, :, None] == trial.quads[complete, None, :]
    low = np.where(match, traces[:, :, None], layer.rings.shape[1]).min(axis=1)
    high = np.where(match, traces[:, :, None], -1).max(axis=1)
    connected = np.all(low == high, axis=1)
    coherent = trial.select(complete).select(connected)
    sections = layer.rings[::-1, low[connected]]
    valid = quad_columns._viable(layer.xyz, sections, True, cfg)
    eligible = coherent.select(valid)
    chosen, left = quad_surface.match(len(wall), eligible, cfg["pairing"])
    by_pair = {tuple(v): i for i, v in enumerate(eligible.faces.tolist())}
    take = np.array([by_pair[tuple(v)] for v in chosen.faces.tolist()], dtype=int)
    report = quad_surface.summary(p, wall, chosen, left, count, len(eligible.faces))
    if np.any(labels[chosen.faces[:, 0]] != labels[chosen.faces[:, 1]]):
        raise ValueError("quadrilateral spans two fluid channels")
    if len(np.unique(labels)) > 1:
        report["by_channel"] = {}
        for k in np.unique(labels):
            n = int(np.sum(labels == k))
            paired = int(np.sum(labels[chosen.faces] == k))
            if paired / n < cfg["pairing"]["min_coverage"]:
                raise ValueError(f"channel {k} quadrilateral coverage below limit")
            report["by_channel"][str(k)] = dict(
                source_triangles=n, quad4=paired // 2, tri3=n - paired, paired_fraction=paired / n
            )
    report.update(
        surface_candidates=len(trial.faces),
        rejected_incomplete=int(np.sum(~complete)),
        rejected_split=int(np.sum(~connected)),
        rejected_columns=int(np.sum(~valid)),
        complete_prism_stacks=int(possible.sum()),
    )
    return chosen, left, sections[:, valid][:, take], report


def _front_depth(layer):
    """Assign transition cells to their slab even where a corner stops early."""
    depth = np.full(len(layer.xyz), -1, dtype=int)
    for k in reversed(range(len(layer.rings))):
        depth[layer.rings[k]] = k
    # A cone center belongs to just one cavity. The cap facing the wall
    # alone cannot tell us its layer, so consider its whole tetrahedral star.
    ids = layer.cells
    extra = depth[ids] < 0
    if extra.any():
        levels = depth[ids].max(axis=1)
        np.maximum.at(depth, ids[extra], np.broadcast_to(levels[:, None], ids.shape)[extra])
    if (depth[ids] < 0).any():
        raise ValueError("unknown depth of an adaptive transition")
    result = depth[ids].max(axis=1)
    if np.any(result < 1):
        raise ValueError("invalid transition layer index")
    return result


def _tet_quality(views):
    """Expose actual mixed Tet4 values without assigning a Tet4 scale to other cells."""
    mixed = views["volume.vtu"]
    cells = mixed.get_cells_type("tetra")
    indices = np.concatenate(
        [np.full(len(block.data), block.type == "tetra") for block in mixed.cells]
    ).nonzero()[0]
    ratio = _metrics(mixed.points, cells)[1]
    ids, local = np.unique(cells, return_inverse=True)
    data = {
        key: [mixed.get_cell_data(key, "tetra")]
        for key in ("RegionID", "Component", "Layer", "Column", "WallTriangle")
    }
    data.update(MeanRatio=[ratio], MixedCellID=[indices])
    views["tet_quality.vtu"] = meshio.Mesh(
        mixed.points[ids],
        [("tetra", local.reshape(-1, 4))],
        point_data={"GlobalNodeID": ids},
        cell_data=data,
    )
    worst = ratio.argmin()
    return dict(
        min_mixed_tet_ratio=float(ratio[worst]),
        worst_mixed_tet=dict(
            cell=int(indices[worst]),
            centroid_m=mixed.points[cells[worst]].mean(axis=0).tolist(),
            region=int(data["RegionID"][0][worst]),
            layer=int(data["Layer"][0][worst]),
            component=int(data["Component"][0][worst]),
        ),
    )


def _trial(old, channels, cfg, digest, angle):
    from .quad_layers import _views

    tet, layer, spacing, footprint, mapping, info, original, groups = _geometry(
        old, channels, cfg, angle
    )
    x, c, regions, a, tags = tet
    wall_ids = np.flatnonzero(old[4] == WALL)
    labels = original[old[3].owners[wall_ids]]
    stack, paths = _stack(layer)
    n_wedges, n_pyramids = len(layer.wedges), len(layer.pyramids)
    start = 3 * n_wedges + 2 * n_pyramids
    core = c[start:]
    n = len(core)
    if cfg["front_style"] == "subdivide":
        from . import quad_collar

        xyz, added, arrays, report, left = quad_collar.generate(
            x, layer, stack, paths, cfg, n + n_pyramids
        )
        cuts = arrays
        key = "subdivision"
    else:
        selected, left, grid, report = _candidates(old, layer, paths, cfg, labels)
        key = "pairing"
        cuts = None
    # Keep every unpaired prism that was actually generated. A stopped
    # column or a taper can have a different number of wedges than designed.
    depth, slot = np.nonzero(paths[:, left] >= 0)
    parent = left[slot]
    retained = paths[depth, parent]
    blank = np.full(n, -1)
    slab = _front_depth(layer)
    levels = np.zeros(n, dtype=int)
    levels[: len(slab) - start] = slab[start:]
    rows = [("tetra", core, levels, blank, blank, groups[start:], regions[start:])]
    if n_pyramids:
        where = 3 * n_wedges + 2 * np.arange(n_pyramids)
        none = np.full(n_pyramids, -1)
        rows.append(
            (
                "pyramid",
                layer.pyramids,
                slab[where],
                none,
                none,
                groups[where],
                regions[where],
            )
        )
    if len(retained):
        rows.append(
            (
                "wedge",
                layer.wedges[retained],
                len(stack) - depth,
                -parent - 2,
                parent,
                groups[3 * retained],
                regions[3 * retained],
            )
        )
    base = n + n_pyramids + len(retained)
    if key == "pairing":
        xyz, added, arrays, _ = quad_columns.build_columns(
            x, stack, cfg, base, selected, np.empty(0, dtype=int), grid, report
        )
        arrays["unpaired"] = left
    if base + sum(len(row[1]) for row in added) > cfg["max_cells"]:
        raise ValueError("adaptive mixed cell budget exceeded")
    rows.extend(
        (family, cells, depth, column, source, labels[source], np.full(len(cells), FLUID))
        for family, cells, depth, column, source in added
    )
    views, stats = _views(
        xyz, rows, a, tags, True, old[3].volumes, original, spacing, footprint, cuts=cuts
    )
    stats.update(_tet_quality(views))
    if stats["min_mixed_tet_ratio"] < cfg["refill"].get("min_mixed_tet_ratio", 0.0):
        raise ValueError("actual mixed Tet4 quality below min_mixed_tet_ratio")
    stats["min_companion_ratio"] = float(a.mean_ratio.min())
    arrays.update(
        wall_triangles=layer.rings[0][layer.columns],
        source_to_output=mapping,
        wall_boundary_ids=wall_ids,
        source_wedges=layer.wedges,
        source_pyramids=layer.pyramids,
        prism_indices=paths,
        reference_tet_ids=np.arange(n_wedges * 3).reshape(-1, 3),
        pyramid_tet_ids=3 * n_wedges + np.arange(n_pyramids * 2).reshape(-1, 2),
        rings=layer.rings,
        wall_columns=layer.columns,
        corner_counts=layer.heights,
    )
    receipt = dict(
        format=1,
        source_manifest_sha256=digest,
        settings=cfg,
        fluid_components=channels,
        **{key: report},
        core=info,
        adaptive_front=layer.report,
        **stats,
    )
    return (views, {"columns.npz": arrays}, receipt), tet if cfg["tet_companion"] else None


def compute(old, channels, cfg, digest):
    """Rank only complete candidates, including the refill and actual mixed transitions."""
    angles = cfg["refill"].get("tip_angles_deg")
    if angles is None:
        return _trial(old, channels, cfg, digest, None)
    attempts = []
    best = None
    for angle in angles:
        try:
            candidate = _trial(old, channels, cfg, digest, angle)
        except ValueError as exc:
            attempts.append(dict(tip_angle_deg=angle, accepted=False, reason=str(exc)))
            continue
        receipt = candidate[0][-1]
        front = receipt["adaptive_front"]
        worst = min(receipt["min_companion_ratio"], receipt["min_mixed_tet_ratio"])
        score = (receipt["spacing"]["passing_faces"], front["full_layer_coverage"], worst)
        attempts.append(
            dict(
                tip_angle_deg=angle,
                accepted=True,
                passing_faces=score[0],
                full_layer_coverage=score[1],
                min_layer_quality=front["min_layer_quality"],
                min_core_quality=receipt["core"]["min_core_quality"],
                min_mixed_tet_ratio=receipt["min_mixed_tet_ratio"],
                min_companion_ratio=receipt["min_companion_ratio"],
            )
        )
        if best is None or score > best[0]:
            best = score, candidate, angle
    if best is None:
        raise ValueError(
            "no tip angle satisfied adaptive layer limits: "
            + " | ".join(row["reason"] for row in attempts)
        )
    _, result, angle = best
    result[0][-1]["adaptive_front"].update(tip_trials=attempts, selected_tip_angle_deg=angle)
    return result
