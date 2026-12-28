"""Reassemble conforming Wedge6 and Pyramid5 cells from anisotropic tetrahedra."""

from pathlib import Path

import meshio
import numpy as np

from . import mesh_archive
from .bundle_io import _hash
from .mixed_transition import _PYRAMID, _cycle, _incidence
from .partition import _load
from .pyramid_quality import pyramid5_metrics
from .quality import _OUTWARD, analyze
from .schema import FLUID, WALL, load_json
from .wedge_quality import _QUAD, _TRI, _wedge_metrics
from .wedge_recovery import Recognition, settings


def _boundaries(p, blocks, regions, a, tags, ports, wall, depth):
    traces = {
        tuple(sorted(f)): (tuple(f), int(tag), int(j >= 0))
        for f, tag, j in zip(a.faces.tolist(), tags, a.neighbors, strict=True)
    }
    at = {tuple(sorted(f)): i for i, f in enumerate(wall.tolist())}
    faces = {3: [], 4: []}
    marks = {3: [], 4: []}
    for face, i, j in _incidence(blocks):
        if j >= 0 and regions[i] == regions[j]:
            continue
        if j >= 0 and regions[i] != FLUID:
            face = face[::-1]
        key = tuple(sorted(face))
        entry = traces.pop(key, None)
        n = len(face)
        count = -1
        source = -1
        if n == 3:
            if entry is None or _cycle(face) != _cycle(entry[0]) or entry[2] != int(j >= 0):
                raise ValueError("recombined triangle differs from source trace")
            tag = entry[1]
            if tag == WALL:
                source = at[key]
                count = int(depth[source])
        else:
            if j >= 0 or key not in ports:
                raise ValueError("unexpected recombined quadrilateral boundary")
            f, g = ports.pop(key)
            if f not in traces or g not in traces:
                raise ValueError("missing source port triangles")
            first, tag, shared = traces.pop(f)
            second, other, inside = traces.pop(g)
            if shared or inside or tag != other or tag == WALL:
                raise ValueError("inconsistent recombined port trace")
            q = p[list(face)]
            tangent = np.roll(q, -1, axis=0) - q
            corner = np.cross(np.roll(tangent, 1, axis=0), tangent)
            for tri in (first, second):
                u, v, w = p[list(tri)]
                if (corner @ np.cross(v - u, w - u) <= 0).any():
                    raise ValueError("folded or reversed port quadrilateral")
        faces[n].append(face)
        marks[n].append((tag, 13 if j >= 0 else 0, source, count))
    if traces or ports:
        raise ValueError("omitted boundary at recombination")
    data = {k: [] for k in ("BoundaryID", "OtherSideID", "WallFaceID", "RecoveredLayers")}
    parts = []
    for n, name in [(3, "triangle"), (4, "quad")]:
        if faces[n]:
            parts.append((name, np.asarray(faces[n])))
            for field, v in zip(data, np.asarray(marks[n]).T, strict=True):
                data[field].append(v)
    return meshio.Mesh(p, parts, cell_data=data)


def generate(p, t, r, tags, options):
    cfg = settings(options)
    p, t, r, tags = map(np.asarray, (p, t, r, tags))
    a = analyze(p, t, r)
    if (
        tags.shape != (len(a.faces),)
        or tags.dtype.kind not in "iu"
        or tags.min() < 1
        or r.dtype.kind not in "iu"
        or not set(np.unique(r)).issubset({10, 20})
    ):
        raise ValueError("invalid recombination boundary or region labels")
    rec = Recognition(p, t, r, a, tags, cfg)
    items, active = rec.candidates()
    good, bridges, ports, passes = rec.close(items, active)
    chosen = [items[k] for k in good]
    wg = np.array([x.cells for x in chosen], dtype=np.int64)
    pg = np.array([g for _, g, _ in bridges], dtype=np.int64).reshape(-1, 2)
    w = np.array([x.wedge for x in chosen], dtype=np.int64)
    py = np.array([c for c, _, _ in bridges], dtype=np.int64).reshape(-1, 5)
    indices = np.r_[wg.ravel(), pg.ravel()]
    if len(indices) != len(np.unique(indices)) or not np.all(r[indices] == FLUID):
        raise ValueError("reused source tetrahedron or mixed material group")
    remaining = np.setdiff1d(np.arange(len(t)), indices)
    wall_id = np.array([x.wall_id for x in chosen])
    layer = np.array([x.layer for x in chosen])
    depth = np.bincount(wall_id, minlength=len(rec.wall))
    full = depth == cfg["layers"]
    if full.mean() < cfg["min_full_coverage"]:
        raise ValueError("insufficient full wedge coverage after conforming closure")
    jac, v = _wedge_metrics(p, w)
    parts = []
    families = []
    data = {
        k: []
        for k in ("RegionID", "Volume_m3", "MixedID", "SourceVolume_m3", "Layer", "WallFaceID")
    }
    source = []
    offset = 0

    def add(name, c, faces, g, volumes, levels, wall):
        nonlocal offset
        if not len(c):
            return
        ids = np.arange(len(c)) + offset
        parts.append((name, c))
        families.append((c, faces))
        source.append(np.pad(g, ((0, 0), (0, 3 - g.shape[1])), constant_values=-1))
        for k, values in zip(
            data, (r[g[:, 0]], volumes, ids, a.volumes[g].sum(axis=1), levels, wall), strict=True
        ):
            data[k].append(values)
        offset += len(c)

    add(
        "tetra",
        t[remaining],
        _OUTWARD.tolist(),
        remaining[:, None],
        a.volumes[remaining],
        np.zeros(len(remaining), dtype=int),
        np.full(len(remaining), -1),
    )
    add("wedge", w, _TRI.tolist() + _QUAD.tolist(), wg, v, layer, wall_id)
    if len(py):
        pv = pyramid5_metrics(p, py)
        add(
            "pyramid",
            py,
            _PYRAMID,
            pg,
            pv["volume"],
            np.array([items[i].layer for _, _, i in bridges]),
            np.array([items[i].wall_id for _, _, i in bridges]),
        )
    newreg = np.concatenate(data["RegionID"])
    vol = np.concatenate(data["Volume_m3"])
    old = np.concatenate(data["SourceVolume_m3"])
    errors = {}
    for k in np.unique(r):
        err = abs(vol[newreg == k].sum() / a.volumes[r == k].sum() - 1.0)
        if not np.isfinite(err) or err > 1.0e-10:
            raise ValueError("recombined material volume differs from source")
        errors[str(k)] = float(err)
    bnd = _boundaries(p, families, newreg, a, tags, ports, rec.wall, depth)
    groups = np.vstack(source)
    origin = np.full(len(t), -1, dtype=np.int64)
    row, col = np.nonzero(groups >= 0)
    origin[groups[row, col]] = row
    if np.any(origin < 0):
        raise ValueError("unassigned source tetrahedron")
    report = dict(
        format=1,
        settings=cfg,
        nodes=len(p),
        source_cells=len(t),
        tet4=len(remaining),
        wedge6=len(w),
        pyramid5=len(py),
        candidates=len(items),
        closure_passes=passes,
        min_wedge_jacobian_m3=float(jac.min()),
        wall_faces=len(rec.wall),
        by_layer={str(k): int(np.sum(layer == k)) for k in range(1, cfg["layers"] + 1)},
        full_face_coverage=float(full.mean()),
        full_area_coverage=float(rec.area[full].sum() / rec.area.sum()),
        min_normal_fraction=float(min(x.min_fraction for x in chosen)),
        max_angle_deg=float(np.degrees(np.arccos(min(1.0, min(x.min_cosine for x in chosen))))),
        max_group_volume_error=float(abs(vol / old - 1).max()),
        regional_volume_error=errors,
    )
    info = dict(
        mixed_to_tets=groups,
        tet_to_mixed=origin,
        wall=rec.wall,
        wall_layers=depth,
        source_volume=old,
        volume=vol,
    )
    meshes = {"volume.vtu": meshio.Mesh(p, parts, cell_data=data), "boundaries.vtu": bnd}
    return meshes, {"mapping.npz": info}, report


def _compute(source, options):
    src = Path(source)
    digest = _hash(src / "manifest.json")
    p, t, r, _, tags, anatomy = _load(src)
    if anatomy is not None:
        raise ValueError("recombination does not yet support anatomical subregions")
    result = generate(p, t, r, tags, options)
    if _hash(src / "manifest.json") != digest:
        raise ValueError("recombination source changed")
    result[-1]["source_manifest_sha256"] = digest
    return result


def export(source, options, out):
    return mesh_archive.publish(out, "recombine.json", *_compute(source, options))


def verify(source, out):
    cfg = load_json(Path(out) / "recombine.json")["settings"]
    return mesh_archive.replay(out, "recombine.json", *_compute(source, cfg))
