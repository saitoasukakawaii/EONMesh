"""Original-to-solver Tri3 boundary fidelity, including separately labelled ports."""

from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import meshio
import numpy as np

from . import surface_certificate, surface_distance
from .bundle_io import _consistent, _hash, _read, _write_json
from .schema import SCALES, WALL, is_outlet, keys, load_json, number

REFERENCE = "surface_reference.vtu"
FINAL = "surface_final.vtu"
PROOF = "surface_certificate.npz"
REPORT = "surface_fidelity.json"
FILES = (REFERENCE, FINAL, PROOF, REPORT)
_DIRECTIONS = ("from_input", "to_input")


class Policy(NamedTuple):
    distance: float
    tag_limits: dict
    controls: dict
    area: float | None
    tag_areas: dict


def settings(cfg, scale):
    """Convert recipe limits to metres before any comparisons."""
    keys(
        cfg,
        ("max_deviation",),
        ("tag_limits", "distance_bound", "max_area_change", "tag_area_limits"),
    )

    def distance(v):
        result = number(v, "surface deviation", positive=False)
        if result < 0:
            raise ValueError("negative surface deviation")
        return result * scale

    def area(v):
        result = number(v, "area change", positive=False)
        if result < 0:
            raise ValueError("negative limit on surface area change")
        return result

    def by_tag(name, validate):
        limits = cfg.get(name, {})
        if not isinstance(limits, dict) or any(
            type(k) is not str
            or not k.isascii()
            or not k.isdecimal()
            or len(k) > 10
            or str(int(k)) != k
            for k in limits
        ):
            raise ValueError("expected decimal boundary IDs for surface " + name)
        return {int(k): validate(v) for k, v in limits.items()}

    controls = surface_distance.settings(cfg.get("distance_bound", {}))
    if "max_uncertainty" in controls:
        controls["max_uncertainty"] *= scale
    return Policy(
        distance(cfg["max_deviation"]),
        by_tag("tag_limits", distance),
        controls,
        area(cfg["max_area_change"]) if "max_area_change" in cfg else None,
        by_tag("tag_area_limits", area),
    )


def _compact(p, f, t):
    p, f, t = map(np.asarray, (p, f, t))
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(p)
        or t.shape != (len(f),)
        or t.dtype.kind not in "iu"
    ):
        raise ValueError("invalid surface fidelity triangle arrays")
    ids, indices = np.unique(f.ravel(), return_inverse=True)
    return p[ids], indices.reshape(-1, 3), t


def _original(path, geom, scale, digest):
    if _hash(path) != digest:
        raise ValueError("reference surface SHA-256 mismatch")
    if "wrapper" in geom:
        from .surface_wrap import _source, settings

        p, f, t = _source(path, geom, settings(geom["wrapper"]))
    else:
        from .surface_prep import prepare

        p, f, t = prepare(
            path,
            geom.get("ports", []),
            geom.get("face_data"),
            geom.get("face_map"),
            kernel=geom.get("kernel", "python"),
        )
    if _hash(path) != digest:
        raise ValueError("reference surface changed while reading")
    return _compact(p * scale, f, t)


def _areas(surface):
    p, f, _ = surface
    a, b, c = p[f.T]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    if not np.isfinite(area).all() or area.min() <= 0:
        raise ValueError("invalid surface fidelity face area")
    return area


def _fields(surface):
    return dict(
        BoundaryID=surface[2],
        Area_m2=_areas(surface),
        PatchFaceIndex=np.full(len(surface[1]), -1, dtype=np.int64),
        DistanceUpperBound_m=np.full(len(surface[1]), np.nan),
        Limit_m=np.full(len(surface[1]), np.nan),
    )


def _compare(original, final, policy, digest, archive=None):
    controls = policy.controls
    labels = sorted(set(map(int, original[2])))
    if (
        set(labels) != set(final[2])
        or WALL not in labels
        or any(t not in (1, WALL) and not is_outlet(t) for t in labels)
    ):
        raise ValueError("surface fidelity requires identical physical boundary labels")
    if (policy.tag_limits.keys() | policy.tag_areas.keys()) - set(labels):
        raise ValueError("unknown boundary ID in surface tag_limits")
    expected = {
        f"{direction}_{tag}_{key}"
        for direction in _DIRECTIONS
        for tag in labels
        for key in surface_certificate.FIELDS
    }
    if archive is not None and (
        len(archive.files) != len(expected) or set(archive.files) != expected
    ):
        raise ValueError("invalid surface certificate arrays")
    traces = {}
    report = dict(version=1, source_sha256=digest, patches={})
    fields = [_fields(original), _fields(final)]
    oriented = "max_match_angle_deg" in controls
    if oriented:
        for data in fields:
            data["MaxAssignedAngle_deg"] = np.full(len(data["BoundaryID"]), np.nan)
    remaining = [controls["max_patches"]] * 2
    low = high = 0.0
    for tag in labels:
        maximum = policy.tag_limits.get(tag, policy.distance)
        rows = [np.flatnonzero(s[2] == tag) for s in (original, final)]
        sides = [(s[0], s[1][r]) for s, r in zip((original, final), rows)]
        area_limit = policy.tag_areas.get(tag, policy.area)
        before = float(fields[0]["Area_m2"][rows[0]].sum())
        after = float(fields[1]["Area_m2"][rows[1]].sum())
        change = after / before - 1
        if not np.isfinite(change) or (area_limit is not None and abs(change) > area_limit + 1e-12):
            raise ValueError(
                f"surface fidelity tag {tag} relative area change {change:g} exceeds {area_limit}"
            )
        entry = dict(
            limit_m=maximum,
            input_area_m2=before,
            final_area_m2=after,
            relative_area_change=change,
            area_change_limit=area_limit,
        )
        for j, direction in enumerate(_DIRECTIONS):
            a, b = sides[j], sides[1 - j]
            prefix = f"{direction}_{tag}_"
            if remaining[j] < len(a[1]):
                raise ValueError("surface fidelity patch budget exhausted")
            cfg = dict(controls, max_patches=remaining[j])
            try:
                if archive is None:
                    from .surface_remesh import Reference

                    recorder = surface_certificate.Recorder()
                    surface_distance.directed(
                        Reference(*a), Reference(*b), maximum, cfg, trace=recorder
                    )
                    arrays = recorder.arrays()
                    traces.update({prefix + name: v for name, v in arrays.items()})
                else:
                    arrays = {k: archive[prefix + k] for k in surface_certificate.FIELDS}
                angles = np.zeros(len(a[1])) if oriented else None
                bound, item = surface_certificate.replay(a, b, arrays, maximum, cfg, angles=angles)
            except ValueError as exc:
                raise ValueError(f"surface fidelity tag {tag} {direction}: {exc}") from exc
            remaining[j] -= item["patches"]
            entry[direction] = item
            data = fields[j]
            data["PatchFaceIndex"][rows[j]] = np.arange(len(rows[j]))
            data["DistanceUpperBound_m"][rows[j]] = bound
            data["Limit_m"][rows[j]] = maximum
            if oriented:
                data["MaxAssignedAngle_deg"][rows[j]] = angles
        entry["measured_m"] = max(entry[d]["witness"]["distance_m"] for d in _DIRECTIONS)
        entry["upper_bound_m"] = max(entry[d]["upper_bound_m"] for d in _DIRECTIONS)
        low = max(low, entry["measured_m"])
        high = max(high, entry["upper_bound_m"])
        report["patches"][str(tag)] = entry
    report.update(measured_m=low, upper_bound_m=high)
    return report, fields, traces


def write(directory, cfg, source, fluid, digest):
    geom = cfg["geometry"]
    scale = SCALES[cfg["units"]]
    policy = settings(geom["surface_fidelity"], scale)
    original = _original(source, geom, scale, digest)
    final = _compact(fluid.points, fluid.faces, fluid.tags)
    report, fields, proof = _compare(original, final, policy, digest)
    for name, (p, f, _), data in zip((REFERENCE, FINAL), (original, final), fields):
        meshio.write_points_cells(
            directory / name, p, [("triangle", f)], cell_data={k: [v] for k, v in data.items()}
        )
    np.savez_compressed(directory / PROOF, **proof)
    _write_json(directory / REPORT, report)
    return report


def _read_map(path):
    mesh = _read(path)
    if (
        len(mesh.cells) != 1
        or mesh.cells[0].type != "triangle"
        or "BoundaryID" not in mesh.cell_data
        or mesh.points.dtype != np.float64
    ):
        raise ValueError("invalid surface fidelity map")
    t = mesh.cell_data["BoundaryID"][0]
    f = mesh.cells[0].data
    if len(np.unique(f)) != len(mesh.points):
        raise ValueError("unreferenced point in surface fidelity map")
    return _compact(mesh.points, f, t), {name: values[0] for name, values in mesh.cell_data.items()}


def _same(actual, expected):
    return all(np.array_equal(x, y) for x, y in zip(actual, expected))


def verify(directory, cfg, fluid, digest, source=None):
    """Check the solver boundary and regenerate both maps without a meshing backend."""
    geom = cfg["geometry"]
    scale = SCALES[cfg["units"]]
    if (
        geom["type"] != "surface"
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("missing surface reference identity")
    policy = settings(geom["surface_fidelity"], scale)
    original, old = _read_map(directory / REFERENCE)
    final, new = _read_map(directory / FINAL)
    if not _same(final, _compact(fluid.points, fluid.faces, fluid.tags)):
        raise ValueError("surface fidelity map differs from final fluid boundary")
    if source is not None and not _same(original, _original(Path(source), geom, scale, digest)):
        raise ValueError("archived reference differs from supplied surface")
    try:
        with np.load(directory / PROOF, allow_pickle=False) as archive:
            report, fields, _ = _compare(original, final, policy, digest, archive)
    except (BadZipFile, TypeError, EOFError) as exc:
        raise ValueError("invalid surface certificate file") from exc
    for recorded, data in zip((old, new), fields):
        if set(recorded) != set(data) or any(
            not (
                recorded[k].shape == v.shape
                and recorded[k].dtype.kind == v.dtype.kind
                and (
                    np.array_equal(recorded[k], v)
                    if v.dtype.kind != "f"
                    else np.allclose(recorded[k], v, rtol=1e-12, atol=0)
                )
            )
            for k, v in data.items()
        ):
            raise ValueError("surface fidelity map differs from replay")
    if not _consistent(load_json(directory / REPORT), report):
        raise ValueError("surface fidelity report differs from replay")
    return report


def check(directory, reference_surface=None):
    """Check only final geometry, fluid solver labels and the surface evidence."""
    from .bundle_geometry import _verify_msh, _volume_boundary
    from .domains import split

    directory = Path(directory)
    manifest = load_json(directory / "manifest.json")
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != 1
        or not isinstance(manifest.get("sha256"), dict)
    ):
        raise ValueError("invalid surface fidelity manifest")
    for name in ("recipe.json", "volume.vtu", "boundaries.vtu", "fluid.msh", *FILES):
        if name not in manifest["sha256"]:
            raise ValueError("missing surface fidelity data " + name)
        if _hash(directory / name) != manifest["sha256"][name]:
            raise ValueError("SHA-256 mismatch: " + name)
    cfg = load_json(directory / "recipe.json")
    if "surface_fidelity" not in cfg["geometry"]:
        raise ValueError("missing surface_fidelity policy")
    minimum = cfg.get("quality", {}).get("min_mean_ratio", 0)
    _, _, points, cells, regions, a, tags = _volume_boundary(directory, minimum)
    fluid = split(points, cells, regions, a, tags)[0]
    _verify_msh(directory / "fluid.msh", fluid)
    return verify(directory, cfg, fluid, manifest.get("source_sha256"), reference_surface)
