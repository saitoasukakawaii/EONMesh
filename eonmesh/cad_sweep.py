"""Automatically partition and sweep compatible multi-volume prismatic CAD."""

from collections import defaultdict
from pathlib import Path

import meshio
import numpy as np

from . import cad, cad_sections, mesh_archive
from .bundle_io import _hash
from .derived import staging, verify_tet, write_tet
from .mixed_basis import FACES, geometry
from .mixed_transition import _incidence
from .schema import SCALES, WALL, keys, load_json, number

_NAMES = {3: "wedge", 4: "hexahedron"}


def settings(raw):
    cfg = dict(
        style="auto",
        max_cells=500000,
        max_volume_error=0.03,
        max_face_area_error=0.05,
        min_tet_quality=0.0,
        tet_companion=True,
    )
    keys(raw, ("units", "volumes", "surfaces", "size", "axial_size"), (*cfg, "max_chord", "axis"))
    cfg.update(raw)
    if (
        not isinstance(cfg["units"], str)
        or cfg["units"] not in SCALES
        or cfg["style"] not in ("auto", "triangles", "quads")
        or type(cfg["max_cells"]) is not int
        or not 1 <= cfg["max_cells"] <= 2000000
        or type(cfg["tet_companion"]) is not bool
    ):
        raise ValueError("invalid CAD sweep settings")
    for k in ("size", "axial_size", "max_chord"):
        if k in cfg:
            number(cfg[k], k)
    for k in ("max_volume_error", "max_face_area_error", "min_tet_quality"):
        if not 0 <= number(cfg[k], k, positive=False) <= 1:
            raise ValueError("invalid CAD sweep tolerance")
    return cfg


def _lattice(levels, spans, groups, profile, axis, cfg):
    increments = np.diff(levels) / cfg["axial_size"]
    if not np.isfinite(increments).all() or increments.max() > cfg["max_cells"]:
        raise ValueError("CAD axial divisions exceed budget")
    count = np.maximum(1, np.ceil(increments - 1e-10).astype(int))
    steps = np.r_[0, np.cumsum(count)]
    total = sum(len(v) * int(count[spans[b] > 0].sum()) for (b, _), v in groups.items())
    if total > cfg["max_cells"]:
        raise ValueError("CAD sweep exceeds max_cells")
    z = np.r_[
        np.concatenate(
            [
                np.linspace(a, b, n, endpoint=False)
                for a, b, n in zip(levels[:-1], levels[1:], count, strict=True)
            ]
        ),
        levels[-1],
    ]
    blocks = []
    parts = []
    patches = []
    layers = []
    n = len(profile)
    for k in (3, 4):
        rows = []
        for (pid, width), faces in groups.items():
            if width != k:
                continue
            for j, tag in enumerate(spans[pid]):
                if not tag:
                    continue
                idx = np.arange(steps[j], steps[j + 1])
                lower = (faces[None] + n * idx[:, None, None]).reshape(-1, k)
                rows.append(np.column_stack((lower, lower + n)))
                parts.append(np.full(len(lower), tag))
                patches.append(np.full(len(lower), pid))
                layers.append(np.repeat(idx, len(faces)))
        if rows:
            blocks.append((_NAMES[k], np.vstack(rows)))
    used = np.unique(np.concatenate([v.ravel() for _, v in blocks]))
    plane, node = np.divmod(used, n)
    p = profile[node] + z[plane, None] * axis
    blocks = [(kind, np.searchsorted(used, rows)) for kind, rows in blocks]
    mapping = dict(
        profile_node=node,
        plane=plane,
        patch=np.concatenate(patches),
        volume=np.concatenate(parts),
        layer=np.concatenate(layers),
        station=z,
        breaks=steps,
    )
    return p, blocks, mapping


def _support(model, p, faces, choices, eps):
    """Match lateral quadrilaterals to trimmed CAD faces, including coplanar seams."""
    v = p[np.asarray(faces)]
    samples = np.concatenate(
        (v, 0.5 * (v + np.roll(v, -1, axis=1)), v.mean(axis=1, keepdims=True)), axis=1
    )
    ids = np.full(len(v), -1, dtype=int)
    chord = np.full(len(v), np.inf)
    normals = np.empty((len(v), 3))
    if not choices:
        raise ValueError("no matching CAD side surface")
    for tag in choices:
        low, high = np.asarray(model.occ.getBoundingBox(2, tag)).reshape(2, 3)
        possible = np.flatnonzero(((v >= low - eps) & (v <= high + eps)).all(axis=(1, 2)))
        if not len(possible):
            continue
        x = samples[possible]
        projection, params = model.getClosestPoint(2, tag, x.ravel())
        y = projection.reshape(x.shape)
        d = np.linalg.norm(y - x, axis=2)
        accept = np.flatnonzero(d[:, :4].max(axis=1) <= eps)
        if not len(accept):
            continue
        if len(choices) > 1:
            accept = np.array([i for i in accept if model.isInside(2, tag, y[i, -1])], dtype=int)
        if not len(accept):
            continue
        idx = possible[accept]
        if (ids[idx] >= 0).any():
            raise ValueError("ambiguous CAD sweep side assignment")
        ids[idx] = tag
        chord[idx] = d[accept].max(axis=1)
        uv = params.reshape(len(x), -1, 2)[accept, -1]
        normals[idx] = np.asarray(model.getNormal(tag, uv.ravel())).reshape(-1, 3)
    if (ids < 0).any() or not np.isfinite(chord).all():
        raise ValueError("swept side does not match a CAD face")
    a, b, c = v[:, :3].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    alignment = np.abs(np.einsum("ij,ij->i", normal, normals)) / np.linalg.norm(normal, axis=1)
    return ids, chord, alignment


def _traces(model, p, blocks, layout, adjacent, ends, exterior, r, cfg):
    faces = _incidence([(v, FACES[k]) for k, v in blocks])
    lateral = defaultdict(list)
    candidates = defaultdict(list)
    for tag, vols in adjacent.items():
        candidates[tuple(vols)].append(tag)
    station = {k: j for j, k in enumerate(layout["breaks"])}
    volume = layout["volume"]
    rows = []
    for f, i, j in faces:
        if j >= 0 and volume[i] == volume[j]:
            continue
        if j >= 0 and r[i] > r[j]:
            f, i, j = f[::-1], j, i
        levels = layout["plane"][list(f)]
        pair = (volume[i],) if j < 0 else tuple(sorted((volume[i], volume[j])))
        if levels.min() == levels.max():
            key = layout["patch"][i], station.get(levels[0])
            tag = ends.get(key)
            if tag not in candidates[pair]:
                raise ValueError("unmatched projected CAD cap")
            rows.append([f, i, j, tag, 0.0, 1.0])
        else:
            if len(f) != 4:
                raise ValueError("expected quadrilateral lateral face")
            lateral[pair].append(len(rows))
            rows.append([f, i, j, -1, 0.0, 0.0])
    caps = set(ends.values())
    eps = max(5e-7, 1.0e-8 * np.ptp(p, axis=0).max())
    for pair, ids in lateral.items():
        choices = [k for k in candidates[pair] if k not in caps]
        tags, chord, cos = _support(model, p, [rows[i][0] for i in ids], choices, eps)
        for i, k, d, q in zip(ids, tags, chord, cos, strict=True):
            rows[i][3:] = [int(k), float(d), float(q)]
    if not rows:
        raise ValueError("missing CAD exterior")
    blocks = []
    arrays = defaultdict(list)
    areas = defaultdict(float)
    for n in (3, 4):
        subset = [entry for entry in rows if len(entry[0]) == n]
        if not subset:
            continue
        f, i, j, tag, err, normal = zip(*subset, strict=True)
        f, i, j, tag, err, normal = map(np.asarray, (f, i, j, tag, err, normal))
        boundary = np.asarray(
            [
                exterior[int(k)] if b < 0 else (WALL if r[a] != r[b] else 0)
                for a, b, k in zip(i, j, tag, strict=True)
            ]
        )
        v = p[f]
        e = v - v[:, :1]
        area = 0.5 * np.linalg.norm(np.cross(e[:, 1:-1], e[:, 2:]).sum(axis=1), axis=1)
        for k in np.unique(tag):
            areas[int(k)] += float(area[tag == k].sum())
        blocks.append(("triangle" if n == 3 else "quad", f))
        for key, value in dict(
            BoundaryID=boundary,
            CADFaceID=tag,
            OwnerID=i,
            NeighborID=j,
            ChordError_m=err * SCALES[cfg["units"]],
            NormalAlignment=normal,
        ).items():
            arrays[key].append(value)
    if set(areas) != set(adjacent):
        raise ValueError("missing CAD face in swept mesh")
    report = {}
    for k, value in sorted(areas.items()):
        target = model.occ.getMass(2, k)
        report[str(k)] = dict(exact=target, mesh=value, relative_error=abs(value / target - 1))
    max_error = max(q["relative_error"] for q in report.values())
    chord = max(row[4] for row in rows)
    if max_error > cfg["max_face_area_error"] or chord > cfg.get("max_chord", np.inf):
        raise ValueError(
            f"CAD boundary approximation exceeded controls: area {max_error:.6g}, sampled chord {chord:.6g}"
        )
    return meshio.Mesh(p * SCALES[cfg["units"]], blocks, cell_data=dict(arrays)), dict(
        surfaces=report,
        max_face_area_error=max_error,
        max_sampled_chord=chord,
        min_normal_alignment=min(row[5] for row in rows),
    )


def _profile(p, groups):
    blocks = []
    tags = []
    for (patch, n), rows in groups.items():
        blocks.append(("triangle" if n == 3 else "quad", rows))
        tags.append(np.full(len(rows), patch))
    # Consolidate blocks of the same type for unambiguous VTU re-reading.
    kinds = sorted(set(k for k, _ in blocks))
    result = []
    labels = []
    for k in kinds:
        result.append((k, np.vstack([t for kind, t in blocks if kind == k])))
        labels.append(
            np.concatenate([tag for tag, (kind, _) in zip(tags, blocks, strict=True) if k == kind])
        )
    return meshio.Mesh(p, result, cell_data={"ProfilePatchID": labels})


def generate(path, raw):
    cfg = settings(raw)
    regions = cad._assignments(cfg["volumes"], "volumes")
    surfaces = cad._assignments(cfg["surfaces"], "surfaces")
    scale = SCALES[cfg["units"]]
    size = cfg["size"]
    options = {
        "Mesh.MeshSizeMin": size,
        "Mesh.MeshSizeMax": size,
        "Mesh.MeshOnlyVisible": 1,
        "Mesh.Algorithm": 6,
        "Mesh.RecombinationAlgorithm": 1,
        "Mesh.MaxNumThreads2D": 1,
    }
    path = Path(path)
    digest = _hash(path)
    with cad._model(path, scale, options) as model:
        volumes, adjacent = cad._topology(model)
        exterior = cad._classify(model, regions, surfaces)
        axis, caps = cad_sections.choose(model, adjacent, exterior, cfg.get("axis"))
        levels, offset, spans, ends, exact = cad_sections.partition(
            model, volumes, adjacent, axis, caps
        )
        x, groups, mapped = cad_sections.profiles(
            model, spans, axis, offset, size, cfg["style"], cfg["max_cells"]
        )
        points, blocks, layout = _lattice(levels, spans, groups, x, axis, cfg)
        r = np.asarray([regions[k] for k in layout["volume"]])
        skin, detail = _traces(model, points, blocks, layout, adjacent, ends, exterior, r, cfg)
    if digest != _hash(path):
        raise ValueError("CAD sweep source changed")
    xyz = points * scale
    jac, volume = zip(*(geometry(k, xyz, c) for k, c in blocks), strict=True)
    volume = np.concatenate(volume)
    jac = np.concatenate(jac)
    if not np.isfinite(jac).all() or jac.min() <= 0:
        raise ValueError("nonpositive CAD sweep Jacobian")
    lengths = np.cumsum([len(c) for _, c in blocks])[:-1]
    data = {
        k: np.split(v, lengths)
        for k, v in dict(
            RegionID=r,
            CADVolumeID=layout["volume"],
            ProfilePatchID=layout["patch"],
            LayerID=layout["layer"] + 1,
            Volume_m3=volume,
            JacobianBound_m3=jac,
        ).items()
    }
    volume_mesh = meshio.Mesh(xyz, blocks, cell_data=data)
    measures = {}
    for tag in volumes:
        target = exact[tag]
        value = float(volume[layout["volume"] == tag].sum() / scale**3)
        measures[str(tag)] = dict(
            exact=target, mesh=value, relative_error=abs(value / target - 1), region=regions[tag]
        )
    error = max(c["relative_error"] for c in measures.values())
    if error > cfg["max_volume_error"]:
        raise ValueError(f"CAD sweep exceeds volume discrepancy limit: {error:.6g}")
    row = dict(
        format=1,
        settings=cfg,
        cad_sha256=digest,
        axis=axis.tolist(),
        levels=levels.tolist(),
        intervals=np.diff(layout["breaks"]).tolist(),
        profile_nodes=len(x),
        mapped_patches=mapped,
        spans={str(k): v.tolist() for k, v in spans.items()},
        nodes=len(xyz),
        hex8=sum(len(v) for k, v in blocks if k == "hexahedron"),
        wedge6=sum(len(v) for k, v in blocks if k == "wedge"),
        min_jacobian_bound_m3=float(jac.min()),
        max_volume_error=error,
        volumes=measures,
        **detail,
    )
    layout["station_m"] = layout.pop("station") * scale
    return (
        {
            "volume.vtu": volume_mesh,
            "boundaries.vtu": skin,
            "profile.vtu": _profile((x + levels[0] * axis) * scale, groups),
        },
        {"layout.npz": layout},
        row,
    )


def _diagonal(rows):
    # Shared profiles and side faces use a single global order.
    if rows.shape[1] == 3:
        return rows
    pos = (rows.argmin(axis=1)[:, None] + np.arange(4)) % 4
    q = np.take_along_axis(rows, pos, axis=1)
    return q[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)


def _companion(data):
    """Sweep a triangulation of the same profile using an axial vertex order."""
    from .collision import check_intersections
    from .quality import analyze

    meshes, _, row = data
    skin = meshes["boundaries.vtu"]
    faces = []
    labels = {}
    for k, block in enumerate(skin.cells):
        markers = skin.cell_data["BoundaryID"][k]
        selected = markers > 0
        tri = _diagonal(block.data[selected])
        codes = np.repeat(markers[selected], block.data.shape[1] - 2)
        labels.update(
            {tuple(sorted(f)): int(val) for f, val in zip(tri.tolist(), codes, strict=True)}
        )
        faces.append(tri)
    check_intersections(skin.points, np.vstack(faces), context="CAD sweep boundary")
    if not row["settings"]["tet_companion"]:
        return None
    volume = meshes["volume.vtu"]
    xyz = volume.points
    tets = []
    material = []
    measures = []
    for k, block in enumerate(volume.cells):
        width = block.data.shape[1] // 2
        cap = block.data[:, :width]
        face = _diagonal(cap)
        top = block.data[:, width:]
        if width == 4:
            start = cap.argmin(axis=1)
            top = np.take_along_axis(top, (start[:, None] + np.arange(4)) % 4, axis=1)
            top = top[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        order = np.argsort(face, axis=1)
        a, b, c = np.take_along_axis(face, order, axis=1).T
        u, v, w = np.take_along_axis(top, order, axis=1).T
        i, j, last = order.T
        reverse = (i > j) ^ (i > last) ^ (j > last)
        part = np.column_stack((a, b, c, w, a, v, b, w, a, u, v, w)).reshape(-1, 3, 4)
        part[reverse] = part[reverse][:, :, [1, 0, 2, 3]]
        tets.append(part.reshape(-1, 4))
        material.append(np.repeat(volume.cell_data["RegionID"][k], 3 * (width - 2)))
        measures.append(volume.cell_data["Volume_m3"][k])
    cells = np.vstack(tets)
    regions = np.concatenate(material)
    result = analyze(xyz, cells, regions, min_mean_ratio=row["settings"]["min_tet_quality"])
    keys_ = [tuple(sorted(f)) for f in result.faces.tolist()]
    if set(keys_) != set(labels):
        raise ValueError("CAD triangulated sweep changed a port or interface")
    tags = np.asarray([labels[key] for key in keys_])
    start = 0
    limit = 0.0
    for block, expected in zip(volume.cells, measures, strict=True):
        count = 3 * (block.data.shape[1] // 2 - 2)
        end = start + count * len(expected)
        total = result.volumes[start:end].reshape(-1, count).sum(axis=1)
        limit = max(limit, float(np.abs(total / expected - 1).max()))
        start = end
    if limit > 1e-10:
        raise ValueError("tetrahedral column volumes differ from profile extrusion")
    row.update(
        tet4=len(cells),
        min_tet_quality=float(result.mean_ratio.min()),
        interface_triangles=int((result.neighbors >= 0).sum()),
        max_column_volume_error=limit,
    )
    return xyz, cells, regions, result, tags


def export(source, options, out):
    data = generate(source, options)
    tet = _companion(data)
    with staging(out) as root:
        if tet is not None:
            data[-1].update(write_tet(root, *tet))
        return mesh_archive.publish(root / "mixed", "sweep.json", *data)


def verify(source, out):
    root = Path(out)
    options = load_json(root / "mixed" / "sweep.json")["settings"]
    data = generate(source, options)
    tet = _companion(data)
    expected = {"mixed"}
    if tet is not None:
        p, t, r, _, tags = tet
        verify_tet(root, (p, t, r, tags))
        data[-1].update(
            input_sha256=_hash(root / "mesh.npz"),
            output_manifest_sha256=_hash(root / "mesh" / "manifest.json"),
        )
        expected.update(("mesh", "mesh.npz", "recipe.json"))
    if any(k.is_symlink() for k in root.iterdir()) or {p.name for p in root.iterdir()} != expected:
        raise ValueError("CAD sweep archive file set differs")
    return mesh_archive.replay(root / "mixed", "sweep.json", *data)
