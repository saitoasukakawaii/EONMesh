"""Generate a fresh quad/tri layer front, conforming transitions and a Tet4 companion."""

from itertools import combinations
from pathlib import Path

import meshio
import numpy as np

from . import layer_insertion, mesh_archive, quad_columns, quad_surface, wall_spacing
from .bundle_io import _hash
from .channel_transfer import identify
from .connectivity import components
from .derived import staging, verify_tet, write_tet
from .domains import label_faces
from .layer_thickness import wall_targets
from .layers import fractions
from .mixed_basis import FACES, geometry
from .mixed_transition import _cycle, _incidence
from .quality import analyze
from .schema import FLUID, INTERFACE, SOLID, WALL, keys, load_json, number
from .topology import source_components
from .transform import _input

NAME = "layers.json"


def settings(options, fsi):
    if isinstance(options, dict) and "refill" in options:
        from .quad_adaptive import settings as adaptive_settings

        return adaptive_settings(options)
    keys(
        options,
        ("boundary_layer",),
        (
            "insertion",
            "front_style",
            "pairing",
            "min_subquad_quality",
            "preserve_wall",
            "min_transition_ratio",
            "max_cells",
            "tet_companion",
        ),
    )
    policy = options["boundary_layer"]
    insertion = layer_insertion.settings(policy, options.get("insertion", {}))
    locked = options.get("preserve_wall", fsi)
    if type(locked) is not bool or (fsi and not locked):
        raise ValueError("a conforming FSI trace must preserve_wall")
    if policy["layers"] < (4 if locked else 2):
        raise ValueError(
            "need four layers for a locked triangular wall, two for a planar quad wall"
        )
    style = options.get("front_style", "pair")
    if style == "pair" and "min_subquad_quality" not in options:
        controls = dict(pairing=quad_surface.settings(options.get("pairing", {})))
    elif style == "subdivide" and "pairing" not in options:
        q = number(options.get("min_subquad_quality", 0.0), "min_subquad_quality", positive=False)
        if not 0 <= q <= 1:
            raise ValueError("invalid min_subquad_quality")
        controls = dict(min_subquad_quality=q)
    else:
        raise ValueError("front_style must be pair or subdivide with matching controls")
    limit = options.get("max_cells", 200000)
    tet = options.get("tet_companion", True)
    floor = number(options.get("min_transition_ratio", 0.0), "min_transition_ratio", positive=False)
    if (
        type(tet) is not bool
        or type(limit) is not int
        or not 1 <= limit <= 500000
        or not 0 <= floor <= 1
    ):
        raise ValueError("invalid mixed layer limits")
    return dict(
        boundary_layer=policy,
        insertion=insertion,
        preserve_wall=locked,
        front_style=style,
        **controls,
        min_transition_ratio=floor,
        max_cells=limit,
        tet_companion=tet,
    )


def _tags(points, faces, regions, a, tags, locked, cuts=None):
    """Consume every tagged reference triangle exactly once, keeping the fluid owner first."""
    remaining = {
        tuple(sorted(f)): (tuple(f), int(tag), bool(j >= 0))
        for f, tag, j in zip(a.faces.tolist(), tags, a.neighbors, strict=True)
    }
    if cuts is not None:
        from .quad_front import refine_traces

        refine_traces(points, remaining, cuts, locked)
    surface = {3: [], 4: []}
    labels = {3: [], 4: []}
    for face, i, j in faces:
        if j >= 0:
            if regions[i] == regions[j]:
                continue
            if regions[i] != FLUID:
                face, i, j = face[::-1], j, i
        if len(face) == 3 or tuple(sorted(face)) in remaining:
            ref = remaining.pop(tuple(sorted(face)), None)
            if ref is None or _cycle(face) != _cycle(ref[0]) or ref[2] != (j >= 0):
                raise ValueError("mixed boundary face or material orientation differs")
            tag = ref[1]
        else:
            pair = [remaining.pop(f) for f in combinations(sorted(face), 3) if f in remaining]
            if len(pair) != 2 or j >= 0 or pair[0][1] != pair[1][1] or any(v[2] for v in pair):
                raise ValueError("quad does not cover exactly two like-tagged exterior triangles")
            tag = pair[0][1]
            if locked and tag == WALL:
                raise ValueError("quad replaced a protected triangular trace")
            xyz = points[list(face)]
            sides = np.roll(xyz, -1, axis=0) - xyz
            corner = np.cross(np.roll(sides, 1, axis=0), sides)
            normals = np.array(
                [np.cross(points[b] - points[a], points[c] - points[a]) for (a, b, c), _, _ in pair]
            )
            if (corner @ normals.T <= 0).any():
                raise ValueError("folded or reversed boundary quadrilateral")
            # The two patches must have identical physical support.
            n = normals[0] / np.linalg.norm(normals[0])
            if np.max(abs((xyz - xyz[0]) @ n)) > 1e-10 * np.ptp(xyz, axis=0).max():
                raise ValueError("nonplanar exterior quadrilateral")
        surface[len(face)].append(face)
        labels[len(face)].append((tag, INTERFACE if j >= 0 else 0, i, j))
    if remaining:
        raise ValueError("unmatched boundary triangles")
    blocks = []
    fields = {k: [] for k in ("BoundaryID", "OtherSideID", "Owner", "Neighbor")}
    for n, kind in ((3, "triangle"), (4, "quad")):
        if surface[n]:
            blocks.append((kind, np.array(surface[n])))
            for name, column in zip(fields, np.asarray(labels[n]).T, strict=True):
                fields[name].append(column)
    return meshio.Mesh(points, blocks, cell_data=fields)


def _domains(old, wall, channels):
    p, t, r, a, tags, _ = old
    index = {tuple(sorted(a.faces[i])): i for i in np.flatnonzero(tags == WALL)}
    wall_ids = np.array([index[tuple(sorted(f))] for f in wall])
    if not np.array_equal(np.sort(wall_ids), np.flatnonzero(tags == WALL)):
        raise ValueError("wall-to-column correspondence differs")
    labels = identify(p, t, r, a, tags, channels)
    return labels, wall_ids


def _audit_domains(faces, volumes, domains, initial_volumes, initial_domains):
    """Verify each material and individual lumen even when a common solid joins them."""
    internal = np.array([(i, j) for _, i, j in faces if j >= 0], dtype=np.int64).reshape(-1, 2)
    a, b = internal.T
    if np.any((domains[a] != domains[b]) & (domains[a] > 0) & (domains[b] > 0)):
        raise ValueError("a transition connects two independent fluid channels")
    same = domains[a] == domains[b]
    groups = components(len(domains), a[same], b[same])
    rooms = {}
    for tag in np.unique(initial_domains):
        selected = domains == tag
        if len(np.unique(groups[selected])) != 1:
            raise ValueError("disconnected mixed layer region")
        original = float(initial_volumes[initial_domains == tag].sum())
        volume = float(volumes[selected].sum())
        error = abs(volume / original - 1)
        if not np.isfinite(error) or error > 2e-9:
            raise ValueError("mixed layer changed a material or channel volume")
        rooms[str(tag)] = dict(cells=int(selected.sum()), volume_m3=volume, relative_error=error)
    return rooms


def _measure_spacing(p, stack, policy, labels, wall_ids):
    """Check every original wall corner, even at seams and paired diagonals."""
    faces = stack[-1, :, 3:]
    ids, thickness, _ = wall_targets(p, faces, policy, 1.0)
    growth = policy.get("growth", 1.0)
    first = np.zeros(len(p))
    first[ids] = thickness * 1000 * fractions(len(stack), growth)[1]
    limits = policy.get("wall_spacing", {})

    def audit(mask):
        return wall_spacing.audit(
            p * 1000, faces[mask], stack[:, mask].reshape(-1, 6), len(stack), first, growth, limits
        )

    row, fields = audit(slice(None))
    if len(np.unique(labels)) > 1:
        row["by_channel"] = {}
        for k in np.unique(labels):
            try:
                result, _ = audit(labels == k)
            except ValueError as exc:
                raise ValueError(f"channel {k} spacing: {exc}") from exc
            row["by_channel"][str(k)] = result
    heights = row["layers"][0]["normal_height_mm"]
    ratios = [layer["growth"] for layer in row["layers"][1:]]
    row.update(
        min_first_normal_m=heights["min"] / 1000,
        max_first_normal_m=heights["max"] / 1000,
        min_growth=min(v["min"] for v in ratios),
        max_growth=max(v["max"] for v in ratios),
        max_angle_deg=float(fields["MaxColumnAngle_deg"].max()),
    )
    fields.update(Component=labels, WallTriangle=np.arange(len(faces)), SourceBoundary=wall_ids)
    footprint = meshio.Mesh(
        p[ids],
        [("triangle", np.searchsorted(ids, faces))],
        point_data={"GlobalNodeID": ids, "DesignFirst_mm": first[ids]},
        cell_data={k: [v] for k, v in fields.items()},
    )
    return row, footprint


def _volume(points, core, rows, old, arrays, channels, a, tags, cfg):
    _, _, r, source, _, _ = old
    n = len(r)
    domain, wall_ids = _domains(old, arrays["wall_triangles"], channels)
    labels = domain[source.owners[wall_ids]]
    spacing, footprint = _measure_spacing(
        points, arrays["source_wedges"], cfg["boundary_layer"], labels, wall_ids
    )
    minus = np.full(n, -1)
    data = [("tetra", core, np.zeros(n, dtype=int), minus, minus, domain, r)]
    data.extend(
        (family, c, layer, column, src, labels[src], np.full(len(c), FLUID))
        for family, c, layer, column, src in rows
    )
    cuts = arrays if cfg["front_style"] == "subdivide" else None
    views, stats = _views(
        points,
        data,
        a,
        tags,
        cfg["preserve_wall"],
        source.volumes,
        domain,
        spacing,
        footprint,
        cuts=cuts,
    )
    return views, wall_ids, stats


def _views(points, rows, a, tags, locked, source_volumes, domain, spacing, footprint, *, cuts=None):
    """Check common mixed incidence, physical traces and volumes before serialization."""
    blocks = []
    incidence = []
    fields = {
        k: []
        for k in (
            "RegionID",
            "Layer",
            "Column",
            "WallTriangle",
            "Component",
            "Volume_m3",
            "JacobianBound_m3",
        )
    }
    counts = {}
    minimum = {}
    for family in ("tetra", "wedge", "pyramid", "hexahedron"):
        parts = [row[1:] for row in rows if row[0] == family]
        if not parts:
            continue
        c, layer, column, src, groups, region = (
            np.concatenate(x) for x in zip(*parts, strict=True)
        )
        bound, volume = geometry(family, points, c)
        blocks.append((family, c))
        incidence.append((c, FACES[family]))
        for key, v in zip(fields, (region, layer, column, src, groups, volume, bound), strict=True):
            fields[key].append(v)
        counts[family] = len(c)
        minimum[family] = float(bound.min())
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("duplicate mixed layer coordinates")
    faces = _incidence(incidence)
    skin = _tags(points, faces, np.concatenate(fields["RegionID"]), a, tags, locked, cuts)
    rooms = _audit_domains(
        faces,
        np.concatenate(fields["Volume_m3"]),
        np.concatenate(fields["Component"]),
        source_volumes,
        domain,
    )
    stats = dict(
        cells=counts,
        min_jacobian_bound_m3=minimum,
        components=rooms,
        spacing=spacing,
        internal_faces=sum(j >= 0 for _, _, j in faces),
        outer_faces=sum(j < 0 for _, _, j in faces),
    )
    views = {
        "volume.vtu": meshio.Mesh(points, blocks, cell_data=fields),
        "boundaries.vtu": skin,
        "footprints.vtu": footprint,
    }
    return views, stats


def _compute(source, options):
    source = Path(source)
    digest = _hash(source / "manifest.json")
    old = _input(source)
    p, t, r, a, tags, _ = old
    channels = source_components(source)
    cfg = settings(options, SOLID in r)
    if "refill" in cfg:
        from .quad_adaptive import compute

        result = compute(old, channels, cfg, digest)
        if _hash(source / "manifest.json") != digest:
            raise ValueError("layer source changed")
        return result
    count = cfg["boundary_layer"]["layers"]
    if len(t) + count * int(np.count_nonzero(tags == WALL)) // 2 > cfg["max_cells"]:
        raise ValueError("minimum mixed layer count exceeds max_cells")
    boundary = {
        tuple(sorted(f)): int(tag)
        for f, tag, j in zip(a.faces, tags, a.neighbors, strict=True)
        if j < 0
    }
    x, c, regions, ext, layout, info = layer_insertion.insert(
        p, t, r, boundary, cfg["boundary_layer"], cfg["insertion"], 1.0, fluid_components=channels
    )
    analysis = analyze(x, c, regions)
    marks = label_faces(analysis, ext)
    stack = layout["wedges"].reshape(count, -1, 6)
    if cfg["front_style"] == "subdivide":
        from . import quad_front

        generator, key = quad_front.generate, "subdivision"
    else:
        generator, key = quad_columns.generate, "pairing"
    xyz, rows, arrays, coverage = generator(x, stack, cfg, len(t))
    views, wall_ids, stats = _volume(
        xyz, c[: len(t)], rows, old, arrays, channels, analysis, marks, cfg
    )
    arrays.update(
        wall_boundary_ids=wall_ids, reference_tet_ids=layout["tetra_ids"].reshape(count, -1, 3)
    )
    if _hash(source / "manifest.json") != digest:
        raise ValueError("layer source changed")
    receipt = dict(
        format=1,
        source_manifest_sha256=digest,
        settings=cfg,
        fluid_components=channels,
        **{key: coverage},
        core=info,
        **stats,
    )
    data = (views, {"columns.npz": arrays}, receipt)
    tet = (x, c, regions, analysis, marks) if cfg["tet_companion"] else None
    return data, tet


def export(source, options, out):
    data, tet = _compute(source, options)
    with staging(out) as root:
        if tet:
            data[-1].update(write_tet(root, *tet, fluid_components=data[-1]["fluid_components"]))
        return mesh_archive.publish(root / "mixed", NAME, *data)


def verify(source, out):
    root = Path(out)
    cfg = load_json(root / "mixed" / NAME)["settings"]
    data, tet = _compute(source, cfg)
    names = {"mixed"}
    if tet:
        names.update(("mesh", "mesh.npz", "recipe.json"))
        p, t, r, _, tags = tet
        verify_tet(root, (p, t, r, tags), fluid_components=data[-1]["fluid_components"])
        data[-1].update(
            input_sha256=_hash(root / "mesh.npz"),
            output_manifest_sha256=_hash(root / "mesh" / "manifest.json"),
        )
    if {p.name for p in root.iterdir()} != names or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("unexpected mixed layer archive files")
    return mesh_archive.replay(root / "mixed", NAME, *data)
