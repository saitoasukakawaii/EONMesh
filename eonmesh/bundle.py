"""Write and verify EONMesh solver files, diagnostics and provenance."""

from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from . import __version__, cad, cad_layers, cad_patches, cad_plan, direct
from .bundle_io import _consistent, _hash, _read, _write_json, _write_msh
from .config import SCALES, load_json, recipe
from .domains import interface_pairs, label_faces, patch_stats, solver_fragment, split
from .quality import analyze


def _write_vtu(directory, points, cells, regions, a, tags, anatomy, lines, layer=None, patches=None, metric=None):
    data = {"RegionID": [regions], "MeanRatio": [a.mean_ratio], "Volume_m3": [a.volumes]}
    if metric is not None:
        data["MetricMeanRatio"] = [metric]
    if anatomy is not None:
        data["AnatomyID"] = [anatomy]
    if layer is not None:
        data["LayerID"] = [layer]
    patch_fields = {}
    if patches is not None:
        entities, selected, zones = patches
        data["LayerPatchID"] = [zones]
        patch_fields = {"CADFaceID": [entities], "LayerPatchID": [selected]}
    sizing = {"TargetSize_m": lines.sample(points)} if lines is not None else {}
    meshio.write_points_cells(
        directory / "volume.vtu",
        points,
        [("tetra", cells)],
        cell_data=data,
        point_data=sizing,
    )
    node_ids, indices = np.unique(a.faces.ravel(), return_inverse=True)
    meshio.write_points_cells(
        directory / "boundaries.vtu",
        points[node_ids],
        [("triangle", indices.reshape(-1, 3))],
        point_data={"VolumeNodeID": node_ids + 1},
        cell_data={
            **patch_fields,
            "BoundaryID": [tags],
            "OtherSideID": [np.where(a.neighbors >= 0, 13, 0)],
            "OwnerRegion": [regions[a.owners]],
        },
    )


def _report(a, domains, pairs, anatomy, regions, lines):
    extra = {}
    if lines is not None:
        extra["centerline"] = lines.stats
    if anatomy is not None:
        if (
            anatomy.dtype.kind not in "iu"
            or anatomy.shape != regions.shape
            or set(anatomy) != {1, 2, 3, 4, 5}
            or not np.array_equal(np.isin(anatomy, [1, 2, 5]), regions == 10)
        ):
            raise ValueError("inconsistent dissection anatomy IDs")
        extra["anatomy"] = {
            str(k): {
                "name": name,
                "tetrahedra": int((anatomy == k).sum()),
                "volume_m3": float(a.volumes[anatomy == k].sum()),
            }
            for k, name in enumerate(
                ["true_lumen", "false_lumen", "flap", "wall_and_caps", "tears"], 1
            )
        }
    return {
        **extra,
        **a.report,
        "length_unit": "m",
        "volume_unit": "m^3",
        "patches": patch_stats(domains),
        "interface_nodes": len(pairs),
        "mode": "fsi" if len(domains) == 2 else "cfd",
    }


def _generate(geometry, scale, source, *, slip_evidence=None, plan_report=None, samples=None,
              surface_report=None, untangle_report=None):
    if direct.enabled(geometry):
        return direct.generate(geometry, scale)
    if geometry["type"] == "tube":
        from . import tube

        return tube.generate(geometry, scale)
    if geometry["type"] == "dissection":
        from . import dissection

        return dissection.generate(geometry, scale)
    if geometry["type"] == "tet_mesh":
        from . import tet_mesh

        return tet_mesh.generate(geometry, scale, source, report=untangle_report)
    if geometry["type"] == "labelled_tet":
        from . import labelled_tet

        return labelled_tet.generate(geometry, scale, source)
    if geometry["type"] == "surface":
        from . import surface

        return surface.generate(geometry, scale, source, report=surface_report)
    options = {} if samples is None else {"samples": samples}
    return cad.generate(geometry, scale, source, slip_evidence=slip_evidence,
                        plan_report=plan_report, **options)


def _layer_backend(geom):
    if direct.enabled(geom):
        return direct
    if cad_layers.enabled(geom):
        return cad_layers
    return None


def _stage(directory, cfg, source, scale, threshold):
    digest = _hash(source) if source else None
    geom = cad.defaults(cfg["geometry"])
    cfg = dict(cfg, geometry=geom)
    slip_evidence = {} if "surface_slip" in geom else None
    planning = {} if cad_plan.enabled(geom) else None
    samples = None
    if "interface" in cfg.get("layer_opt", {}):
        from . import interface_cad, layer_opt

        settings = layer_opt.settings(cfg)
        if settings["interface"]["max_slide"]:
            samples = interface_cad.Samples(settings)
    surface_report = {"units": cfg["units"]} if geom["type"] == "surface" else None
    untangle_report = {} if geom["type"] == "tet_mesh" and "untangle" in geom else None
    with cad.meshing_report(geom) as gmsh_report:
        points, cells, regions, boundary, *fields = _generate(
            geom, scale, source, slip_evidence=slip_evidence, plan_report=planning, samples=samples,
            surface_report=surface_report, untangle_report=untangle_report
        )
    backend = _layer_backend(geom)
    layer = fields.pop() if backend else None
    local = fields.pop() if backend is cad_layers and cad_patches.local(geom) else None
    inserted = geom["type"] == "tet_mesh" and "boundary_layer" in geom
    if inserted:
        from shutil import copyfile

        from .layer_insertion import BEFORE as CORE_BEFORE
        from .layer_insertion import REPORT as INSERTION_REPORT

        copyfile(source, directory / CORE_BEFORE)
        _write_json(directory / INSERTION_REPORT, fields.pop())
    layout = fields[0] if fields and isinstance(fields[0], dict) else None
    anatomy = fields[0] if fields and layout is None else None
    if source and _hash(source) != digest:
        raise ValueError("geometry file changed during meshing")
    optimizing = any(k in cfg for k in ("adapt", "meshopt", "repair", "spr", "layer_opt"))
    a = analyze(points, cells, regions, min_mean_ratio=0 if optimizing else threshold)
    tags = label_faces(a, boundary)
    metric = column_order = None
    if "spr" in cfg or "layer_opt" in cfg:
        from . import tet_pipeline

        points, cells, a, tags, metric, column_order = tet_pipeline.write(
            directory, cfg, scale, points, cells, regions, a, tags, boundary, layer, local, samples=samples
        )
    if slip_evidence is not None:
        from .cad_slip import write

        if layer is not None:
            points, a = direct.slide_ports(points, cells, regions, layer, a, tags, scale,
                                           geom["surface_slip"], slip_evidence)
        write(directory, slip_evidence, cells, regions)
    domains = split(points, cells, regions, a, tags)
    if geom["type"] in ("labelled_tet","tet_mesh") or layer is not None or planning is not None:
        from .topology import audit_domains

        if not audit_domains(domains,geometry=geom)["strict_pass"]:
            raise ValueError("imported domains fail strict connectivity/boundary audit")
    lines = None
    if "centerline" in cfg:
        from .centerline import extract

        lines = extract(domains[0], cfg["centerline"], scale)
        lines.write(directory / "centerline.vtu")
    if "adapt" in cfg:
        from .adapt import remesh

        before_adaptation = (points, cells, regions, a, tags)
        metric_snapshot = None
        if "metric_gradation" in cfg["adapt"]:
            metric_snapshot = directory / "adaptation_metric.vtu"
        elif cfg["adapt"]["mode"] in ("anisotropic", "anisotropic-centerline"):
            from .metric import write_snapshot

            write_snapshot(directory / "adaptation_metric.vtu", points, cfg["adapt"], scale, lines)
        points, cells, regions, a, tags, audit = remesh(
            points, cells, regions, a, tags, cfg["adapt"], scale, lines,
            metric_snapshot=metric_snapshot
        )
        if "quality_guard" in cfg["adapt"]:
            from .adapt_guard import apply

            points, cells, regions, a, tags = apply(
                directory, before_adaptation, (points, cells, regions, a, tags), audit, cfg["adapt"]
            )
        if "meshopt" not in cfg and a.mean_ratio.min() < threshold:
            raise ValueError("MMG3D result below min_mean_ratio")
        domains = split(points, cells, regions, a, tags)
        _write_json(directory / "adaptation.json", audit)
    if "meshopt" in cfg:
        from .pdeopt import optimize

        meshio.write_points_cells(directory / "meshopt_before.vtu", points,
                                  [("tetra", cells)], cell_data={"RegionID": [regions]})
        points, a, audit = optimize(points, cells, regions, a, tags, cfg["meshopt"], threshold)
        domains = split(points, cells, regions, a, tags)
        _write_json(directory / "meshopt.json", audit)
    if "repair" in cfg:
        from .repair import write

        points, a = write(directory, points, cells, regions, anatomy, tags, a, cfg["repair"],
                          layer=layer, protected=None if layout is None else layout.get("adaptive_nodes", layout["wedges"]))
        if a.mean_ratio.min() < threshold:
            raise ValueError("repair result below min_mean_ratio")
        domains = split(points, cells, regions, a, tags)
    pairs = []
    if len(domains) == 2:
        pairs = interface_pairs(*domains)
        np.savetxt(
            directory / "interface.csv",
            pairs,
            fmt="%d",
            delimiter=",",
            header="fluid_node_id,solid_node_id",
            comments="",
        )
    for domain in domains:
        _write_msh(directory / (domain.name + ".msh"), domain)
    patches = cad_patches.align(local, a) if local is not None else None
    _write_vtu(directory, points, cells, regions, a, tags, anatomy, lines, layer, patches, metric)
    if layer is not None:
        args = (geom, scale, points, cells, regions, layer, a, tags)
        if column_order is not None:
            result = cad_layers.audit(*args, patches, column_order=column_order)
        else:
            result = backend.audit(*args, patches) if patches is not None else backend.audit(*args)
        _write_json(directory / "direct.json", result)
    if planning is not None:
        cad_plan.verify(planning, geom, a, tags, regions, layer)
        _write_json(directory / "cad_plan.json", planning)
    if layout is not None:
        from .prisms import write

        write(directory, points, cells, regions, a, tags, geom, layout, scale=scale)
    report = _report(a, domains, pairs, anatomy, regions, lines)
    _write_json(directory / "quality.json", report)
    _write_json(directory / "eonsim.json", solver_fragment(domains))
    _write_json(directory / "recipe.json", cfg)
    versions = ["numpy", "meshio"]
    if inserted:
        versions.extend(["libigl","scipy"])
    if geom["type"] == "tet_mesh" and "untangle" in geom:
        versions.append("scipy")
    if geom["type"] == "surface":
        mesher = {"netgen": "netgen-mesher", "pdel3d": "gmsh", "tetgen": "tetgen"}
        versions += ["libigl", mesher[geom.get("backend", "tetgen")]]
        if (isinstance(geom.get("wall", {}).get("thickness"), dict) or "port_sizing" in geom
                or {"adaptive_front", "branch_repair"} & geom.get("boundary_layer", {}).keys()):
            versions.append("scipy")
        if "wrapper" in geom:
            versions.extend(["scipy", "scikit-image"])
        if "spacing" in geom.get("surface_size", {}).get("centerline", {}):
            versions += ["scipy", "scikit-image", "vtk"]
    if geom["type"] == "cad":
        versions.append("gmsh")
        if geom["algorithm"] == "tetgen":
            versions.append("tetgen")
        if planning is not None and layer is None:
            versions += ["libigl", "scipy"]
    if layer is not None:
        versions += ["libigl", "scipy"] if backend is cad_layers else ["gmsh", "scipy"]
    if geom["type"] == "dissection":
        versions.append("scipy")
    if lines is not None:
        versions += ["scipy", "scikit-image", "vtk"]
    if "adapt" in cfg:
        versions += ["scipy", "libigl"]
    if "spr" in cfg and cfg["spr"].get("ratio", 1.5) > 1:
        versions.append("scipy")
    if source and source.suffix.lower() == ".vtp":
        versions.append("vtk")
    _write_json(
        directory / "manifest.json",
        {
            "format": 1,
            "eonmesh": __version__,
            "source_sha256": digest,
            "dependencies": {k: metadata.version(k) for k in versions},
            **({"gmsh_meshing": gmsh_report} if gmsh_report is not None else {}),
            **({"surface_stages": surface_report} if surface_report is not None else {}),
            **({"untangle": untangle_report} if untangle_report is not None else {}),
            "sha256": {path.name: _hash(path) for path in directory.iterdir()},
        },
    )


def build(config_path, destination):
    """Publish only a verified directory. Never merge stale files into a run."""
    cfg, source, scale, threshold = recipe(config_path)
    from ._native import preflight

    preflight(cfg)  # Fail before starting an expensive CAD build.
    if cfg["geometry"]["type"] == "hybrid":
        from . import hybrid

        return hybrid.build(config_path, destination)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"output already exists: {destination}. Choose a new output path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".eonmesh-") as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir()
        _stage(staging, cfg, source, scale, threshold)
        report = check(staging)
        if destination.exists():
            raise FileExistsError(f"output already exists: {destination}")
        staging.rename(destination)
    return report


def _verify_msh(path, domain):
    with path.open("rb") as f:
        if f.readline().strip() != b"$MeshFormat" or f.readline().strip() != b"2.2 0 8":
            raise ValueError(f"{path.name}: expected Gmsh 2.2 ASCII")
    m = _read(path)
    if [b.type for b in m.cells] != ["triangle", "tetra"] or not (
        np.array_equal(m.points, domain.points)
        and np.array_equal(m.cells[0].data, domain.faces)
        and np.array_equal(m.cells[1].data, domain.cells)
    ):
        raise ValueError(f"{path.name}: coordinates or connectivity do not match VTU")
    for field in ("gmsh:physical", "gmsh:geometrical"):
        if (
            field not in m.cell_data
            or not np.array_equal(m.cell_data[field][0], domain.tags)
            or not np.all(m.cell_data[field][1] == domain.region)
        ):
            raise ValueError(f"{path.name}: incorrect {field} labels")


def check(directory):
    """Reconstruct quality, patches and interface from exported files without a backend."""
    directory = Path(directory)
    if (directory / "hybrid.json").exists():
        from . import hybrid

        return hybrid.check(directory)
    manifest = load_json(directory / "manifest.json")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sha256"), dict):
        raise ValueError("invalid output manifest")
    entries = manifest["sha256"]
    required = {
        "volume.vtu",
        "boundaries.vtu",
        "fluid.msh",
        "quality.json",
        "recipe.json",
        "eonsim.json",
    }
    cfg = load_json(directory / "recipe.json")
    backend = _layer_backend(cfg["geometry"])
    if cad_plan.enabled(cfg["geometry"]):
        required.add("cad_plan.json")
    if backend:
        required.add("direct.json")
    elif "boundary_layer" in cfg["geometry"]:
        from .prisms import FILES

        required.update(FILES)
        if cfg["geometry"]["type"] == "tet_mesh":
            from .layer_insertion import BEFORE as CORE_BEFORE
            from .layer_insertion import REPORT as INSERTION_REPORT

            required.update((CORE_BEFORE, INSERTION_REPORT))
    if "centerline" in cfg:
        required.add("centerline.vtu")
    if "adapt" in cfg:
        domain = cfg["adapt"].get("domain", "all")
        if domain not in ("all", "fluid"):
            raise ValueError("invalid recorded adaptation domain")
        if domain == "fluid" and ("quality_guard" not in cfg["adapt"] or
                                  cfg["adapt"].get("preserve_surface", True) is not True):
            raise ValueError("fluid-only adaptation requires a fixed surface and guard snapshots")
        required.add("adaptation.json")
        if cfg["adapt"]["mode"] in ("anisotropic", "anisotropic-centerline"):
            required.add("adaptation_metric.vtu")
        if "quality_guard" in cfg["adapt"]:
            from .adapt_guard import FILES

            required.update(FILES)
    if "surface_slip" in cfg["geometry"]:
        from .cad_slip import BEFORE, REPORT

        if ((cfg["geometry"]["type"] != "cad" and not direct.enabled(cfg["geometry"]))
                or any(k in cfg for k in ("adapt", "meshopt"))):
            raise ValueError("invalid CAD slip workflow")
        required.update((BEFORE, REPORT))
    if "meshopt" in cfg:
        required.update(("meshopt.json", "meshopt_before.vtu"))
    if "spr" in cfg or "layer_opt" in cfg:
        from . import tet_pipeline

        required.update(tet_pipeline.required(cfg))
    if "repair" in cfg:
        from .repair import BEFORE, REPORT

        required.update((BEFORE, REPORT))
    if (directory / "solid.msh").exists() or (directory / "interface.csv").exists():
        required.update(("solid.msh", "interface.csv"))
    if manifest.get("format") != 1 or set(entries) != required:
        raise ValueError("incomplete or invalid output manifest")
    for name in sorted(required):
        if _hash(directory / name) != entries[name]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    minimum = cfg.get("quality", {}).get("min_mean_ratio", 0)
    volume = _read(directory / "volume.vtu")
    surface = _read(directory / "boundaries.vtu")
    if [b.type for b in volume.cells] != ["tetra"] or [b.type for b in surface.cells] != [
        "triangle"
    ]:
        raise ValueError("expected Tet4 volume and Tri3 boundary")
    points, cells = volume.points, volume.cells[0].data
    regions = volume.cell_data["RegionID"][0]
    a = analyze(points, cells, regions, min_mean_ratio=minimum)
    anatomy = volume.cell_data["AnatomyID"][0] if cfg["geometry"]["type"] in ("dissection", "labelled_tet") else None
    lines = None
    if "centerline" in cfg:
        from .centerline import read

        lines = read(directory / "centerline.vtu")
        if not np.allclose(
            volume.point_data["TargetSize_m"], lines.sample(points), rtol=1e-12, atol=0
        ):
            raise ValueError("inconsistent target size")
    intermediate_report = a.report
    if "meshopt" in cfg:
        from .pdeopt import verify_bundle

        intermediate_report = verify_bundle(directory, points, cells, regions, cfg["meshopt"],
                                            minimum, surface.cell_data["BoundaryID"][0])
    if "adapt" in cfg:
        audit = load_json(directory / "adaptation.json")
        if not _consistent(audit["after"], intermediate_report) or audit["mode"] != cfg["adapt"]["mode"]:
            raise ValueError("inconsistent adaptation report")
        settings = cfg["adapt"]
        if "quality_guard" in settings:
            from .adapt_guard import verify

            selected = (points, cells, regions, a, surface.cell_data["BoundaryID"][0])
            if "meshopt" in cfg:
                prior = _read(directory / "meshopt_before.vtu")
                selected = (prior.points, cells, regions, None, selected[4])
            verify(directory, audit, settings, selected, SCALES[cfg["units"]])
        from .mmg_metric_input import settings as metric_input_settings

        metric_policy = metric_input_settings(settings)
        if metric_policy is not None:
            from .adapt_guard import FILES, read_snapshot
            from .mmg_metric_input import verify_snapshot as verify_graded_snapshot

            source_state = read_snapshot(directory / FILES[0])
            verify_graded_snapshot(directory / "adaptation_metric.vtu", source_state, settings,
                                   SCALES[cfg["units"]], lines, audit)
        elif settings["mode"] in ("anisotropic", "anisotropic-centerline"):
            from .metric import verify_snapshot

            input_points = None
            if "quality_guard" in settings:
                from .adapt_guard import FILES, read_snapshot

                input_points = read_snapshot(directory / FILES[0])[0]
            verify_snapshot(directory / "adaptation_metric.vtu", settings, SCALES[cfg["units"]],
                            lines, audit["metric"], input_points)
        if metric_policy is None and "metric_gradation" in audit:
            raise ValueError("unexpected metric gradation receipt")
        if audit["preserve_surface"] != settings.get("preserve_surface", True) or (
            ("-nosurf" in audit["arguments"]) != audit["preserve_surface"]
        ):
            raise ValueError("adaptation boundary policy mismatch")
        for k, v in intermediate_report["regions"].items():
            old = audit["before"]["regions"][k]["volume"]["sum"]
            if not old > 0:
                raise ValueError("invalid input volume")
            change = v["volume"]["sum"] / old - 1
            if (
                abs(change) > settings.get("max_volume_change", 0.01) + 1e-12
                or abs(audit["relative_volume_change"][k] - change) > 1e-12
            ):
                raise ValueError("inconsistent volume change")
    for name, metric in (("MeanRatio", a.mean_ratio), ("Volume_m3", a.volumes)):
        if not np.allclose(volume.cell_data[name][0], metric, rtol=1e-12, atol=0):
            raise ValueError(f"{name} is inconsistent with geometry")
    surface_ids, local = np.unique(a.faces.ravel(), return_inverse=True)
    if not (
        np.array_equal(surface.point_data["VolumeNodeID"], surface_ids + 1)
        and np.array_equal(surface.points, points[surface_ids])
        and np.array_equal(surface.cells[0].data, local.reshape(-1, 3))
        and np.array_equal(surface.cell_data["OtherSideID"][0], np.where(a.neighbors >= 0, 13, 0))
        and np.array_equal(surface.cell_data["OwnerRegion"][0], regions[a.owners])
    ):
        raise ValueError("boundary VTU is inconsistent with tetrahedra")
    tags = surface.cell_data["BoundaryID"][0]
    layer = volume.cell_data.get("LayerID", [None])[0]
    patches = cad_patches.read_fields(cfg["geometry"], volume, surface)
    column_order = None
    if "spr" in cfg or "layer_opt" in cfg:
        column_order = tet_pipeline.verify(
            directory, cfg, SCALES[cfg["units"]], volume, a, tags, layer, patches
        )
    elif "MetricMeanRatio" in volume.cell_data:
        raise ValueError("unexpected SPR quality field")
    if backend:
        args = (cfg["geometry"], SCALES[cfg["units"]], points, cells, regions, layer, a, tags)
        if column_order is not None:
            expected = cad_layers.audit(*args, patches, column_order=column_order)
        else:
            expected = backend.audit(*args, patches) if patches is not None else backend.audit(*args)
        if not _consistent(load_json(directory/"direct.json"), expected):
            if backend is cad_layers:
                raise ValueError("inconsistent CAD layer report")
            raise ValueError("inconsistent direct tube layer report")
    elif layer is not None:
        raise ValueError("unexpected LayerID on a non-direct mesh")
    if cad_plan.enabled(cfg["geometry"]):
        cad_plan.verify(load_json(directory/"cad_plan.json"), cfg["geometry"], a, tags, regions, layer)
    after_slip = points
    if "repair" in cfg:
        from .repair import verify

        protected = None
        if cfg["geometry"]["type"] == "surface" and "boundary_layer" in cfg["geometry"]:
            with np.load(directory / "fluid_prisms.npz", allow_pickle=False) as layout:
                protected = layout.get("adaptive_nodes", layout["wedges"])
        after_slip = verify(directory, points, cells, regions, anatomy, tags, cfg["repair"],
                            layer=layer, protected=protected)
    if "surface_slip" in cfg["geometry"]:
        from .cad_slip import verify

        verify(directory, after_slip, cells, regions, cfg["geometry"]["surface_slip"],
               physical_tags=tags, layer=layer)
    domains = split(points, cells, regions, a, tags)
    if "boundary_layer" in cfg["geometry"] and not backend:
        from .prisms import verify

        verify(directory, points, cells, regions, a, tags, cfg["geometry"], scale=SCALES[cfg["units"]])
        if cfg["geometry"]["type"] == "tet_mesh":
            from .layer_insertion import verify as verify_insertion

            verify_insertion(directory, cfg["geometry"], SCALES[cfg["units"]], manifest.get("source_sha256"),
                             points, cells, regions, tags)
    if lines is not None:
        lines.validate(domains[0].tags, cfg["centerline"], SCALES[cfg["units"]])
    if (cfg["geometry"]["type"] in ("labelled_tet","tet_mesh") or layer is not None
            or cad_plan.enabled(cfg["geometry"])):
        from .topology import audit_domains

        if not audit_domains(domains,geometry=cfg["geometry"])["strict_pass"]:
            raise ValueError("imported domains fail strict connectivity/boundary audit")
    for domain in domains:
        _verify_msh(directory / (domain.name + ".msh"), domain)
    if ("solid.msh" in required) != (len(domains) == 2):
        raise ValueError("domain count does not match manifest")
    pairs = []
    if len(domains) == 2:
        pairs = interface_pairs(*domains)
        recorded = np.loadtxt(
            directory / "interface.csv", dtype=np.int64, delimiter=",", skiprows=1
        )
        if not np.array_equal(recorded, pairs):
            raise ValueError("interface mapping does not match mesh")
    if load_json(directory / "eonsim.json") != solver_fragment(domains):
        raise ValueError("EONSim fragment does not match mesh")
    report = _report(a, domains, pairs, anatomy, regions, lines)
    if not _consistent(load_json(directory / "quality.json"), report):
        raise ValueError("quality report does not match geometry")
    return report
