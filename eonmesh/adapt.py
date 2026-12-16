"""MMG3D adaptation of a single conforming labelled mesh, before domain splitting."""

import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from .config import keys, number
from .quality import analyze


def executable():
    try:
        import mmg3d

        base = Path(mmg3d.__file__).resolve().parent
        for name in ("mmg3d_O3", "mmg3d", "mmg3d.exe", "mmg3d_O3.exe"):
            if (base / name).is_file():
                return str(base / name)
    except ImportError:
        pass
    for name in ("mmg3d_O3", "mmg3d"):
        binary = shutil.which(name)
        if binary:
            return binary
    raise ValueError("MMG3D not found. Install eonmesh[mmg] or put mmg3d on PATH")


def _run(root, args):
    cmd = [executable(), "-in", "input.mesh", "-out", "result.meshb", "-v", "0", *args]
    try:
        proc = subprocess.run(
            cmd, cwd=root, capture_output=True, text=True, errors="replace", timeout=900
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("MMG3D timed out") from exc
    dest = root / "result.meshb"
    if proc.returncode or not dest.is_file():
        raise ValueError(f"MMG3D failed ({proc.returncode}): {(proc.stdout + proc.stderr)[-1000:]}")
    version = re.search(r"(?:MMG3D, Release |MODULE MMG3D: )([\d.]+)", proc.stdout)
    try:
        mesh = meshio.read(dest)
    except (SystemExit, meshio.ReadError) as exc:
        raise ValueError("invalid MMG3D result") from exc
    return mesh, version[1] if version else "unknown"


def _check_surfaces(old, new, tol):
    """Check geometric triangles and their labels even if MMG renumbered nodes."""
    p, f, t = old
    q, g, u = new
    from scipy.spatial import cKDTree

    ids = np.unique(f)
    other = np.unique(g)
    if len(ids) != len(other):
        raise ValueError("MMG3D changed a locked boundary node count")
    distances, indices = cKDTree(p[ids]).query(q[other])
    if np.any(distances > tol) or len(np.unique(indices)) != len(ids):
        raise ValueError("MMG3D moved locked boundary nodes")
    mapping = np.full(len(q), -1)
    mapping[other] = ids[indices]

    def canonical(triangles, labels):
        return {
            tuple(face): int(tag) for face, tag in zip(np.sort(triangles, axis=1).tolist(), labels)
        }

    if canonical(f, t) != canonical(mapping[g], u):
        raise ValueError("MMG3D changed locked boundary connectivity or labels")


def remesh(points, cells, regions, a, tags, config, scale, lines=None, *, metric_snapshot=None):
    keys(
        config,
        ("mode",),
        ("size", "preserve_surface", "hausdorff", "gradation", "max_volume_change", "quality_guard", "metric", "axial_ratio", "domain", "metric_neighbors", "metric_radius", "metric_gradation"),
    )
    from .mmg_metric_input import settings as metric_input_settings

    metric_policy = metric_input_settings(config)
    if metric_snapshot is not None and metric_policy is None:
        raise ValueError("graded metric snapshot requires metric_gradation")
    if "quality_guard" in config:
        from .adapt_guard import settings

        settings(config["quality_guard"])
    domain = config.get("domain", "all")
    if domain not in ("all", "fluid"):
        raise ValueError("adapt.domain must be all or fluid")
    if domain == "fluid":
        from .adapt_domain import remesh_fluid

        return remesh_fluid(points,cells,regions,a,tags,config,scale,lines)
    mode = config["mode"]
    preserve = config.get("preserve_surface", True)
    if type(preserve) is not bool:
        raise ValueError("preserve_surface must be boolean")
    limit = number(config.get("max_volume_change", 0.01), "max_volume_change", positive=False)
    grad = number(config.get("gradation", 1.3), "gradation")
    if not 0 <= limit < 1 or grad <= 1:
        raise ValueError("max_volume_change must be in [0,1), gradation must exceed 1")
    args = ["-hgrad", str(grad)]
    if preserve:
        args += ["-nosurf"]
    elif "hausdorff" not in config:
        raise ValueError("set hausdorff when changing the surface")
    if "hausdorff" in config:
        args += ["-hausd", str(number(config["hausdorff"], "hausdorff"))]
    if "size" in config and mode != "uniform":
        raise ValueError("only uniform mode accepts size")
    if ("metric" in config and mode != "anisotropic" or
            ("axial_ratio" in config or "metric_neighbors" in config or "metric_radius" in config) and mode != "anisotropic-centerline"):
        raise ValueError("metric or centerline tensor controls specified for wrong adaptation mode")
    metric = None
    metric_receipt = None
    if mode in ("anisotropic", "anisotropic-centerline"):
        from .metric import field, file_values

        if metric_policy is not None:
            from .mmg_metric_input import prepare, write_snapshot

            raw, metric, metric_receipt = prepare((points, cells, regions, a, tags), config, scale, lines)
            if metric_snapshot is not None:
                write_snapshot(metric_snapshot, points, raw, metric)
        else:
            metric = field(points, config, scale, lines)
        sizes = file_values(metric)
    elif mode == "centerline" and lines is not None:
        sizes = lines.sample(points) / scale
    elif mode == "uniform":
        sizes = np.full(len(points), number(config.get("size"), "size"))
    elif mode == "optimize":
        sizes = None
        args += ["-optim"]
    else:
        raise ValueError("expected uniform, optimize, centerline, anisotropic or anisotropic-centerline mode")
    with TemporaryDirectory(prefix="eonmesh-mmg-") as folder:
        root = Path(folder)
        meshio.write_points_cells(
            root / "input.mesh",
            points / scale,
            [("triangle", a.faces), ("tetra", cells)],
            cell_data={"medit:ref": [tags, regions]},
        )
        if sizes is not None:
            with (root / "metric.sol").open("w", encoding="ascii") as out:
                out.write(
                    f"MeshVersionFormatted 2\nDimension 3\nSolAtVertices\n{len(sizes)}\n1 {3 if metric is not None else 1}\n"
                )
                np.savetxt(out, sizes, fmt="%.17g")
                out.write("End\n")
            args += ["-sol", "metric.sol"]
        mesh, version = _run(root, args)
    q = mesh.points * scale
    tets = mesh.get_cells_type("tetra")
    region = mesh.get_cell_data("medit:ref", "tetra")
    faces = mesh.get_cells_type("triangle")
    markers = mesh.get_cell_data("medit:ref", "triangle")
    result = analyze(q, tets, region)
    if set(regions) != set(region) or set(tags) != set(markers):
        raise ValueError("MMG3D lost regions or boundary markers")
    lookup = {tuple(row): int(v) for row, v in zip(np.sort(faces, axis=1).tolist(), markers)}
    if len(lookup) != len(faces) or len(faces) != len(result.faces):
        raise ValueError("MMG3D changed surface coverage")
    try:
        labels = np.array([lookup[tuple(row)] for row in np.sort(result.faces, axis=1).tolist()])
    except KeyError as exc:
        raise ValueError("MMG3D returned untagged boundary faces") from exc
    if preserve:
        tol = max(float(np.max(np.abs(points))), scale) * 1e-12
        _check_surfaces((points, a.faces, tags), (q, result.faces, labels), tol)
    from .collision import check_intersections

    check_intersections(q, result.faces, context="MMG3D output")
    delta = {}
    for key, prior in a.report["regions"].items():
        now = result.report["regions"][key]
        change = now["volume"]["sum"] / prior["volume"]["sum"] - 1
        if abs(change) > limit + 1e-12:
            raise ValueError(
                f"MMG3D relative volume change {change:.4g} in region {key} exceeds limit"
            )
        delta[key] = change
    audit = {
        "mmg3d": version,
        "mode": mode,
        "preserve_surface": preserve,
        "arguments": args,
        "before": a.report,
        "after": result.report,
        "relative_volume_change": delta,
    }
    if metric is not None:
        from .metric import stats

        audit["metric"] = stats(metric)
        if metric_receipt is not None:
            audit["metric_gradation"] = metric_receipt
    return q, tets, region, result, labels, audit
