"""Join EONSim per-face wall history to the undeformed Gmsh surface."""

import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .conformal import flatten_surface

METRICS = ("WSS_Pa", "TAWSS_Pa", "OSI", "RRT_Pa_inv")
_COLUMNS = {
    "step", "time_s", "region", "node_a", "node_b", "node_c", "area0_m2",
    "WSS_x_Pa", "WSS_y_Pa", "WSS_z_Pa", "elapsed_s", "TAWSS_Pa",
    "OSI", "OSI_defined", "RRT_Pa_inv", "RRT_finite", "RRT_divergent",
}


def _finite(raw, key):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"non-finite {key}")
    return value


def _row(row):
    step, region = int(row["step"]), int(row["region"])
    nodes = tuple(sorted(int(row["node_" + k]) for k in "abc"))
    if step < 0 or region < 0 or nodes[0] < 1 or len(set(nodes)) != 3:
        raise ValueError("invalid step, region or node IDs")
    time = _finite(row["time_s"], "time_s")
    elapsed = _finite(row["elapsed_s"], "elapsed_s")
    area = _finite(row["area0_m2"], "area0_m2")
    if elapsed < 0 or area <= 0:
        raise ValueError("invalid accumulation window or area0_m2")
    keys = ("OSI_defined", "RRT_finite", "RRT_divergent")
    if any(row[key] not in ("0", "1") for key in keys):
        raise ValueError("invalid OSI/RRT validity flags")
    defined, finite, divergent = (row[key] == "1" for key in keys)
    if finite and divergent or defined != (finite or divergent):
        raise ValueError("inconsistent OSI and RRT validity flags")

    def optional(key, valid):
        if valid != bool(row[key].strip()):
            raise ValueError(f"inconsistent validity flag or window for {key}")
        return _finite(row[key], key) if valid else None

    tawss = optional("TAWSS_Pa", elapsed > 0)
    osi = optional("OSI", defined)
    rrt = optional("RRT_Pa_inv", finite)
    if (tawss is not None and tawss < 0 or osi is not None and not 0 <= osi <= 0.5
            or rrt is not None and rrt <= 0 or not elapsed and defined
            or divergent and osi != 0.5):
        raise ValueError("invalid TAWSS/OSI/RRT")
    wss = _finite(math.hypot(*(_finite(row[f"WSS_{k}_Pa"], "WSS") for k in "xyz")), "WSS")
    return nodes, (step, time, elapsed), (region, area, wss, tawss, osi, rrt, int(divergent))


def _read_wall(paths, step, label):
    records = {}
    frame = None
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if not _COLUMNS.issubset(rows.fieldnames or ()):
                raise ValueError(f"{path}: incomplete EONSim wall CSV header")
            for row in rows:
                try:
                    if step is not None and int(row["step"]) != step:
                        continue
                    if any(row[key] is None for key in _COLUMNS):
                        raise ValueError("truncated row")
                    nodes, stamp, values = _row(row)
                    if frame is not None and stamp != frame:
                        raise ValueError("multiple steps or time windows, check ranks and --step")
                    if nodes in records:
                        raise ValueError(f"duplicate wall face {nodes}")
                    records[nodes] = values
                    frame = stamp
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{rows.line_num}: {exc}") from exc
    if not records:
        raise ValueError("no wall records for requested step")
    keys = sorted(records)
    regions, areas, *fields = zip(*(records[k] for k in keys))
    sample = dict(label=label, step=frame[0], time_s=frame[1], elapsed_s=frame[2])
    sample.update(zip((*METRICS, "RRT_divergent"), fields))
    return keys, np.asarray(regions), np.asarray(areas), sample


def _read_reference(mesh, keys, area0, tag):
    """Read only the requested nodes and Tri3 boundary, retaining global IDs.

    Gmsh IDs need not be consecutive or appear in file order. Replacing them
    with row numbers leads to plausible, but incorrect, maps on symmetric meshes.
    """
    wanted = set(keys)
    used = sorted({n for face in keys for n in face})
    index = {n: i for i, n in enumerate(used)}
    xyz = np.full((len(index), 3), np.nan)
    matched, counts = {}, {}
    with Path(mesh).open(encoding="utf-8") as src:
        if (src.readline().strip() != "$MeshFormat"
                or src.readline().split()[:2] != ["2.2", "0"]):
            raise ValueError("expected EONSim ASCII Gmsh 2.2 reference mesh in metres")
        for line in src:
            if line.strip() == "$Nodes":
                for _ in range(int(src.readline())):
                    raw = src.readline().split()
                    if len(raw) != 4:
                        raise ValueError("invalid Gmsh node")
                    i = index.get(int(raw[0]))
                    if i is not None:
                        if not np.isnan(xyz[i]).all():
                            raise ValueError("duplicate Gmsh node ID")
                        xyz[i] = [_finite(value, "coordinate") for value in raw[1:]]
                if src.readline().strip() != "$EndNodes":
                    raise ValueError("incomplete Gmsh nodes")
            elif line.strip() == "$Elements":
                for _ in range(int(src.readline())):
                    row = src.readline().split()
                    if len(row) < 3:
                        raise ValueError("invalid Gmsh element")
                    if row[1] != "2":
                        continue
                    if int(row[2]) < 1 or len(row) != int(row[2]) + 6:
                        raise ValueError("expected tagged Tri3 elements")
                    physical = int(row[3])
                    counts[physical] = counts.get(physical, 0) + 1
                    key = tuple(sorted(map(int, row[-3:])))
                    if key in wanted:
                        if key in matched:
                            raise ValueError(f"duplicate Gmsh wall face {key}")
                        matched[key] = physical
                if src.readline().strip() != "$EndElements":
                    raise ValueError("incomplete Gmsh elements")
    if len(matched) != len(keys) or not np.isfinite(xyz).all():
        raise ValueError("CSV nodes or wall faces missing from reference mesh")
    tags = set(matched.values())
    if tag is None and len(tags) == 1:
        tag = next(iter(tags))
    if tags != {tag} or counts[tag] != len(keys):
        raise ValueError("expected a complete single wall tag, check --wall-tag and MPI ranks")
    tri = np.array([[index[n] for n in key] for key in keys])
    a, b, c = xyz[tri].transpose(1, 0, 2)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.allclose(area0, area, rtol=1e-8, atol=0):
        raise ValueError("area0_m2 mismatch: check reference mesh, node IDs and metre units")
    return used, xyz, tri, tag


def _region_names(path):
    if path is None:
        return {}
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("expected anatomy.json or dissection.json")
    if isinstance(source.get("regions"), list):
        names = dict(enumerate(source["regions"]))
    elif {"true_region", "false_region"} <= source.keys() and isinstance(source.get("tears"), dict):
        names = {int(source["true_region"]): "true_lumen",
                 int(source["false_region"]): "false_lumen"}
        if len(names) != 2:
            raise ValueError("duplicate dissection region")
        for key, tear in source["tears"].items():
            if not isinstance(tear, dict):
                raise ValueError("invalid dissection tear")
            if "region" in tear:
                if int(tear["region"]) in names:
                    raise ValueError("duplicate dissection region")
                names[int(tear["region"])] = key
    else:
        raise ValueError("expected regions or named dissection regions")
    if any(not isinstance(name, str) or not name.strip() for name in names.values()):
        raise ValueError("invalid anatomical region name")
    return names


def _summary(samples, area, ids):
    weights = area[ids]
    total = float(weights.sum())

    def mean(values, valid):
        if not valid.any():
            return None
        return float(np.average(values[valid], weights=weights[valid]))

    result = {}
    for name in METRICS:
        values = [np.asarray(s[name], dtype=float)[ids] for s in samples]
        masks = [np.isfinite(v) for v in values]
        common = np.logical_and.reduce(masks)
        result[name] = dict(
            mean=[mean(v, m) for v, m in zip(values, masks)],
            valid_fraction=[float(weights[m].sum() / total) for m in masks],
            common_fraction=float(weights[common].sum() / total),
            common_mean=[mean(v, common) for v in values],
        )
        if len(samples) == 2:
            result[name]["delta"] = mean(values[0] - values[1], common)
    result["RRT_divergent_fraction"] = [
        float(np.average(np.asarray(s["RRT_divergent"])[ids], weights=weights)) for s in samples
    ]
    return dict(faces=len(ids), area0_m2=total, metrics=result)


def build_atlas(mesh, wall, *, compare=None, step=None, wall_tag=None, anatomy=None,
                label="A", compare_label="B", max_k=2.5):
    """Return a JSON-ready map with source IDs and reference-area statistics."""
    keys, regions, area, first = _read_wall(wall, step, label)
    samples = [first]
    if compare is not None:
        keys_b, regions_b, area_b, second = _read_wall(compare, step, compare_label)
        if (keys != keys_b or not np.array_equal(regions, regions_b)
                or not np.allclose(area, area_b, rtol=1e-12, atol=0)):
            raise ValueError("comparison needs identical reference faces, regions and areas")
        if any(not math.isclose(first[k], second[k], abs_tol=1e-12, rel_tol=1e-12)
               for k in ("time_s", "elapsed_s")):
            raise ValueError("comparison needs matching physical times and averaging windows")
        samples.append(second)
    nodes, xyz, tri, tag = _read_reference(mesh, keys, area, wall_tag)
    names = _region_names(anatomy)
    if anatomy and set(regions) - names.keys():
        raise ValueError("anatomical region names do not cover all wall faces")
    charts = flatten_surface(xyz, tri, regions, max_k=max_k)
    count = len(keys)
    uv = np.empty((count, 3, 2))
    chart_id = np.empty(count, dtype=int)
    k = np.empty(count)
    ratio = np.empty(count)
    for i, chart in enumerate(charts):
        ids = chart.faces
        tri[ids] = chart.nodes[chart.triangles]
        uv[ids] = chart.uv[chart.triangles]
        chart_id[ids] = i
        k[ids] = chart.distortion
        ratio[ids] = chart.area_scale
    regions_report = []
    for value in np.unique(regions):
        ids = np.flatnonzero(regions == value)
        regions_report.append(dict(
            id=int(value), name=names.get(value, str(value)),
            charts=np.unique(chart_id[ids]).tolist(), max_k=float(k[ids].max()),
            **_summary(samples, area, ids),
        ))
    report = dict(
        wall_tag=tag, nodes=len(nodes), charts=len(charts), max_k_limit=max_k,
        max_k=float(k.max()), p95_k=float(np.percentile(k, 95)),
        area_ratio_range=[float(ratio.min()), float(ratio.max())],
        regions=regions_report, **_summary(samples, area, np.arange(count)),
    )
    return dict(
        schema="eonmesh.wall-atlas.v1", report=report, node_ids=nodes,
        xyz_m=xyz.tolist(), triangles=tri.tolist(), region=regions.tolist(),
        chart=chart_id.tolist(), uv_m=uv.tolist(), area0_m2=area.tolist(),
        K=k.tolist(), area_ratio=ratio.tolist(), samples=samples,
    )


def _write_faces(path, atlas):
    samples = atlas["samples"]
    columns = ["face", "region", "chart", "node_a", "node_b", "node_c",
               "u_a_m", "v_a_m", "u_b_m", "v_b_m", "u_c_m", "v_c_m",
               "area0_m2", "K", "area_ratio"]
    for prefix in ("A", "B")[:len(samples)]:
        columns.extend(f"{prefix}_{name}" for name in (*METRICS, "RRT_divergent"))
    if len(samples) == 2:
        columns.extend(f"delta_{key}" for key in METRICS)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for i, tri in enumerate(atlas["triangles"]):
            row = [i, atlas["region"][i], atlas["chart"][i]]
            row.extend(atlas["node_ids"][j] for j in tri)
            row.extend(v for xy in atlas["uv_m"][i] for v in xy)
            row.extend(atlas[k][i] for k in ("area0_m2", "K", "area_ratio"))
            for sample in samples:
                row.extend(sample[name][i] for name in (*METRICS, "RRT_divergent"))
            if len(samples) == 2:
                for name in METRICS:
                    a, b = (s[name][i] for s in samples)
                    row.append(a - b if a is not None and b is not None else None)
            writer.writerow(row)


def _packed_coordinates(atlas):
    """Lay out charts in the XZ plane for the native Mac viewer (Z up)."""
    uv = np.array(atlas["uv_m"])
    chart = np.asarray(atlas["chart"])
    count = atlas["report"]["charts"]
    cols = math.ceil(math.sqrt(count))
    centers = []
    for i in range(count):
        ids = np.flatnonzero(chart == i)
        xy = uv[ids].reshape(-1, 2)
        # Rotate the long axis towards +X, without mirroring or stretching.
        _, axes = np.linalg.eigh(np.cov(xy.T))
        a, b = axes[:, -1]
        uv[ids] = uv[ids] @ np.array([[a, -b], [b, a]])
        bounds = uv[ids].reshape(-1, 2)
        uv[ids] -= (bounds.max(axis=0) + bounds.min(axis=0)) / 2
        centers.append((i % cols, -(i // cols)))
    spacing = np.ptp(uv.reshape(-1, 2), axis=0) * 1.08
    uv += (spacing * np.asarray(centers))[chart, None, :]
    xyz = np.zeros((*uv.shape[:2], 3))
    xyz[:, :, [0, 2]] = uv
    return xyz


def _write_vtu(directory, atlas):
    """Each triangle gets private vertices so point-field viewers never average faces."""
    import meshio

    xyz = _packed_coordinates(atlas)
    node_ids = np.asarray(atlas["node_ids"])[atlas["triangles"]]
    samples = atlas["samples"]
    complete, partial = {}, {}
    for key in ("TAWSS_Pa", "WSS_Pa", "OSI", "RRT_Pa_inv"):
        fields = {f"{letter}_{key}": np.asarray(s[key], dtype=float)
                  for letter, s in zip("AB", samples)}
        if len(samples) == 2:
            fields["delta_" + key] = fields["A_" + key] - fields["B_" + key]
        valid = np.all(np.isfinite(list(fields.values())), axis=0)
        if valid.all():
            complete.update(fields)
        elif valid.any():
            partial[key] = (np.flatnonzero(valid), fields)

    def write(name, ids, fields):
        geometry = {k: np.asarray(atlas[k]) for k in ("K", "area_ratio", "region", "chart")}
        fields = {**fields, **geometry}
        point_data = {k: np.repeat(v[ids], 3) for k, v in fields.items()}
        point_data["mesh_node_id"] = node_ids[ids].ravel()
        cells = [("triangle", np.arange(3 * len(ids)).reshape(-1, 3))]
        meshio.write_points_cells(
            directory / name, xyz[ids].reshape(-1, 3), cells, point_data=point_data,
            cell_data={"face": [ids], "area0_m2": [np.asarray(atlas["area0_m2"])[ids]]},
        )

    write("atlas.vtu", np.arange(len(xyz)), complete)
    # Native point fields must be finite. Do not substitute zeros on undefined support.
    for key, (ids, fields) in partial.items():
        write(f"valid_{key}.vtu", ids, fields)


def export_atlas(mesh, wall, out, *, vtu=False, **options):
    """Publish the viewer and machine-readable files as one new directory."""
    out = Path(out)
    if out.exists():
        raise ValueError(f"output already exists: {out}")
    atlas = build_atlas(mesh, wall, **options)
    payload = json.dumps(atlas, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("wall_atlas.html").read_text(encoding="utf-8")
    html = template.replace("__ATLAS_JSON__", payload.replace("<", r"\u003c"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        (stage / "index.html").write_text(html, encoding="utf-8")
        (stage / "atlas.json").write_text(payload, encoding="utf-8")
        _write_faces(stage / "faces.csv", atlas)
        if vtu:
            _write_vtu(stage, atlas)
        stage.rename(out)
    return atlas["report"]
