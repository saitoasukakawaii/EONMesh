"""Import CAD solids and mesh their common OCC subdivision with Gmsh."""

import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import RLock
from uuid import uuid4

import numpy as np

from . import cad_plan
from .schema import EXTERIOR, FLUID, SCALES, SOLID, WALL, is_outlet, keys, number, vector

# Gmsh's current model and options are process-wide, even for different callers.
_LOCK = RLock()
_RECEIPT = ContextVar("gmsh_receipt", default=None)


def algorithm_id(name):
    ids = {"delaunay": 1, "frontal": 4, "pdel3d": 11}
    if not isinstance(name, str) or name not in ids:
        raise ValueError("geometry.algorithm must be delaunay, frontal or pdel3d")
    return ids[name]


def defaults(geom):
    """Resolve CAD defaults without modifying the caller or old archived recipes."""
    if geom.get("type") != "cad":
        return geom
    native = "native_delaunay" in geom
    gmsh_only = (geom.get("kernel") == "native" or geom.get("optimize_netgen")
                 or geom.get("refinement_balls") or "near_wall" in geom or "surface_slip" in geom)
    algo = geom.get("algorithm", "delaunay" if native or gmsh_only else "tetgen")
    if algo == "tetgen" and (native or gmsh_only):
        raise ValueError("tetgen cannot combine with native_delaunay or Gmsh volume options")
    result = dict(geom, algorithm=algo)
    if native or algo == "tetgen":
        result.setdefault("threads", min(8, os.cpu_count() or 1))
    return result


def meshing_options(geom):
    # Pin old recipes to their original serial algorithm even on Gmsh 5.
    algorithm = 1 if geom.get("type") == "cad" and geom.get("algorithm") == "tetgen" else (
        algorithm_id(geom.get("algorithm", "delaunay"))
    )
    threads = geom.get("threads", min(4, os.cpu_count() or 1) if algorithm == 11 else 1)
    if type(threads) is not int or not 1 <= threads <= 1024:
        raise ValueError("geometry.threads must be an integer in [1, 1024]")
    return {
        "Mesh.Algorithm3D": algorithm,
        "General.NumThreads": threads,
        "Mesh.MaxNumThreads3D": threads,
    }


@contextmanager
def meshing_report(geom):
    """Collect parallel meshing evidence only while publishing this bundle."""
    report = None
    if geom.get("type") == "surface" and geom.get("backend") == "pdel3d":
        geom = dict(geom, algorithm="pdel3d")
    if geom.get("algorithm") == "pdel3d":
        report = dict(requested="pdel3d", threads=meshing_options(geom)["General.NumThreads"], fills=[])
    token = _RECEIPT.set(report)
    try:
        yield report
    finally:
        _RECEIPT.reset(token)


def _record_fill(report, messages):
    # Gmsh leaves Algorithm3D set to 11 even when it falls back to del3d.
    lines = "\n".join(messages)
    exports = len(re.findall(r"Done exporting \d+ tets", lines))
    fallback = "falling back to delaunay" in lines.lower()
    if exports or fallback or "Done meshing 3D" in lines:
        report["fills"].append(dict(
            parallel_exports=exports,
            observed_threads=[int(n) for n in re.findall(r"Delaunay of \d+ points on (\d+) threads?", lines)],
            serial_fallback=fallback,
        ))


@contextmanager
def _session(options):
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install eonmesh[cad] and the Gmsh runtime (libGLU)") from exc

    with _LOCK:
        if options.get("Mesh.Algorithm3D") == 11 and gmsh.GMSH_API_VERSION_MAJOR < 5:
            raise ValueError("pdel3d requires Gmsh 5 or later. Install eonmesh[cad]")
        owned = not gmsh.isInitialized()
        if owned:
            gmsh.initialize(readConfigFiles=False, interruptible=False)
        model, opt = gmsh.model, gmsh.option
        previous = model.getCurrent()
        saved = {}
        name = f"eonmesh-{uuid4().hex}"
        try:
            saved_unit = opt.getString("Geometry.OCCTargetUnit")
            model.add(name)
            for key, value in {"General.Terminal": 0, "General.NumThreads": 1, **options}.items():
                saved[key] = opt.getNumber(key)
                opt.setNumber(key, value)
            opt.setString("Geometry.OCCTargetUnit", "MM")
            report = _RECEIPT.get()
            if report is None or not owned:
                # Never stop, clear or take over a caller's logger.
                yield model
            else:
                gmsh.logger.start()
                try:
                    yield model
                    _record_fill(report, gmsh.logger.get())
                finally:
                    gmsh.logger.stop()
        except (ValueError, MemoryError):
            raise
        except Exception as exc:
            raise ValueError(f"Gmsh failed: {exc}") from exc
        finally:
            if owned:
                gmsh.finalize()
            elif model.getCurrent() == name:
                model.remove()
                model.setCurrent(previous)
                opt.setString("Geometry.OCCTargetUnit", saved_unit)
                for key, value in saved.items():
                    opt.setNumber(key, value)


@contextmanager
def _model(path, scale, options):
    ext = path.suffix.lower()
    if ext not in (".step", ".stp", ".brep"):
        raise ValueError("expected a .step, .stp or .brep CAD file")
    if ext != ".brep" and scale != SCALES["mm"]:
        raise ValueError("STEP requires units 'mm' (OpenCASCADE target unit)")
    if not path.is_file():
        raise ValueError(f"CAD file not found: {path}")
    with _session(options) as model:
        fmt = "brep" if ext == ".brep" else "step"
        shapes = model.occ.importShapes(str(path), format=fmt)
        bodies = [entity for entity in shapes if entity[0] == 3]
        if not bodies:
            raise ValueError("CAD file contains no closed volume")
        if len(bodies) > 1:
            # One common topology eliminates separate coincident interface meshes.
            model.occ.fragment(bodies[:1], bodies[1:])
        model.occ.synchronize()
        yield model


def _topology(model):
    volumes = [tag for _, tag in model.getEntities(3)]
    adjacent = {}
    for dim, tag in model.getEntities(2):
        parents = sorted(map(int, model.getAdjacencies(dim, tag)[0]))
        if len(parents) not in (1, 2):
            raise ValueError(f"CAD surface {tag} must bound one or two volumes")
        adjacent[tag] = parents
    if not volumes or not adjacent:
        raise ValueError("empty CAD subdivision")
    return volumes, adjacent


def inspect(path: Path, units: str) -> dict:
    """List IDs after fragmentation. Coordinates and measures use the recipe units."""
    if not isinstance(units, str) or units not in SCALES:
        raise ValueError("units must be m, cm, mm or um")
    with _model(Path(path), SCALES[units], {}) as model:
        volumes, adjacent = _topology(model)
        occ = model.occ

        def describe(dim, tag):
            return {
                "id": tag,
                "bounds": list(occ.getBoundingBox(dim, tag)),
                "center_of_mass": list(occ.getCenterOfMass(dim, tag)),
                "volume" if dim == 3 else "area": occ.getMass(dim, tag),
            }

        return {
            "units": units,
            "volumes": [describe(3, tag) for tag in volumes],
            "surfaces": [
                {**describe(2, tag), "adjacent_volumes": parents}
                for tag, parents in adjacent.items()
            ],
        }


def _assignments(groups, name):
    if not isinstance(groups, dict) or (name == "volumes" and not groups):
        raise ValueError(f"cad.{name} must map string tags to entity ID lists")
    mapping = {}
    for key, ids in groups.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or key[0] == "0":
            raise ValueError(f"invalid {name} physical tag {key!r}")
        tag = int(key)
        if name == "volumes":
            valid = tag in (FLUID, SOLID)
        else:
            valid = tag in (1, WALL, 11, 12, EXTERIOR) or is_outlet(tag)
        if not valid:
            raise ValueError(f"unsupported {name} physical tag {key}")
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{name}.{key} requires a nonempty list of entity IDs")
        for entity in ids:
            if type(entity) is not int or entity <= 0 or entity in mapping:
                raise ValueError(f"invalid or repeated CAD ID {entity!r} in {name}")
            mapping[entity] = tag
    return mapping


def _classify(model, regions, tags):
    volumes, adjacent = _topology(model)
    if set(volumes) != set(regions) or FLUID not in regions.values():
        raise ValueError(f"assign all post-fragment volume IDs {volumes} with fluid tag 10")
    if not tags.keys() <= adjacent.keys():
        raise ValueError(f"unknown CAD surface IDs {sorted(tags.keys() - adjacent.keys())}")
    fsi = SOLID in regions.values()
    has_interface = False
    exterior = {}
    for face, parents in adjacent.items():
        if len(parents) == 2:
            if face in tags:
                raise ValueError(f"internal surface {face} must not be tagged")
            has_interface |= regions[parents[0]] != regions[parents[1]]
            continue
        if regions[parents[0]] == FLUID:
            tag = tags.get(face, None if fsi else WALL)
            if tag is None or not (tag == 1 or is_outlet(tag) or (tag == WALL and not fsi)):
                raise ValueError(f"invalid or missing fluid exterior tag on surface {face}")
        else:
            tag = tags.get(face, EXTERIOR)
            if tag not in (11, 12, EXTERIOR):
                raise ValueError(f"invalid solid exterior tag on surface {face}")
        exterior[face] = tag

    used = set(exterior.values())
    if used != {WALL} and (1 not in used or not any(map(is_outlet, used))):
        raise ValueError("fluid requires an inlet (1) and an outlet (2 or >=100)")
    if fsi and (not has_interface or not {11, 12, EXTERIOR} <= used):
        raise ValueError("FSI requires a shared interface and solid tags 11, 12 and 14")
    if not fsi and WALL not in used:
        raise ValueError("CFD requires a wall (3)")
    return exterior


def _balls(config, size):
    if not isinstance(config, list) or not all(isinstance(b, dict) for b in config):
        raise ValueError("refinement_balls must be a list of objects")
    for ball in config:
        keys(ball, ("center", "radius", "size"))
        x, y, z = vector(ball["center"], "ball.center")
        radius = number(ball["radius"], "ball.radius")
        local = number(ball["size"], "ball.size")
        if local >= size:
            raise ValueError("ball.size must be smaller than cad.size")
        yield {
            "XCenter": x,
            "YCenter": y,
            "ZCenter": z,
            "Radius": radius,
            "VIn": local,
            "VOut": size,
        }


def _near_wall(model, config, regions, size):
    """Restrict an OCC distance field to the interiors of fluid volumes."""
    keys(config, ("size", "thickness"), ("transition", "surfaces"))
    local = number(config["size"], "near_wall.size")
    width = number(config["thickness"], "near_wall.thickness")
    transition = number(config.get("transition", width), "near_wall.transition")
    if local >= size:
        raise ValueError("near_wall.size must be smaller than cad.size")
    _, adjacent = _topology(model)
    interfaces = {tag for tag, parents in adjacent.items()
                  if {regions[p] for p in parents} == {FLUID, SOLID}}
    faces = config.get("surfaces", sorted(interfaces))
    if (not isinstance(faces, list) or not faces
            or any(type(i) is not int or i not in interfaces for i in faces)
            or len(set(faces)) != len(faces)):
        raise ValueError("near_wall.surfaces requires distinct FSI interface CAD face IDs")
    field = model.mesh.field
    distance = field.add("Distance")
    field.setNumbers(distance, "FacesList", faces)
    field.setNumber(distance, "Sampling", 70)
    threshold = field.add("Threshold")
    for key, value in {"InField": distance, "SizeMin": local, "SizeMax": size,
                       "DistMin": width, "DistMax": width + transition}.items():
        field.setNumber(threshold, key, value)
    restricted = field.add("Restrict")
    field.setNumber(restricted, "InField", threshold)
    field.setNumber(restricted, "IncludeBoundary", 0)
    field.setNumbers(restricted, "VolumesList", [i for i, tag in regions.items() if tag == FLUID])
    return restricted


def _extract(mesh, regions, exterior, scale, *, native=False):
    ids, coords, _ = mesh.getNodes(returnParametricCoord=False)
    if not native:
        order = np.argsort(ids)
        ids = ids[order]
        points = coords.reshape(-1, 3)[order] * scale

    def elements(dim, entity):
        types, _, nodes = mesh.getElements(dim, entity)
        if list(types) != ([4] if dim == 3 else [2]) or not len(nodes[0]):
            raise ValueError(f"expected a nonempty linear simplex mesh on entity {(dim, entity)}")
        if native:
            return nodes[0].reshape(-1, dim + 1)
        # Gmsh IDs need not be dense or in the same order as the coordinates.
        indices = np.searchsorted(ids, nodes[0])
        if np.any(indices >= len(ids)) or not np.array_equal(ids[indices], nodes[0]):
            raise ValueError("Gmsh element references an unknown node")
        return indices.reshape(-1, dim + 1)

    cells, labels = [], []
    for entity, region in sorted(regions.items()):
        tets = elements(3, entity)
        cells.append(tets)
        labels.append(np.full(len(tets), region, dtype=np.int64))
    if native:
        from _eonmesh import cad_mesh

        triangles, patches = [], []
        for entity, tag in exterior.items():
            group = elements(2, entity)
            triangles.append(group)
            patches.append(np.full(len(group), tag, dtype=np.int64))
        return cad_mesh(ids, coords.reshape(-1, 3), np.vstack(cells), np.concatenate(labels),
                        np.vstack(triangles), np.concatenate(patches), scale)
    boundary = {}
    for entity, tag in exterior.items():
        for tri in np.sort(elements(2, entity), axis=1).tolist():
            face = tuple(tri)
            if face in boundary:
                raise ValueError("duplicate CAD exterior triangle")
            boundary[face] = tag
    return points, np.vstack(cells), np.concatenate(labels), boundary


def _background(model, balls, fields):
    field = model.mesh.field
    for ball in balls:
        index = field.add("Ball")
        for key, value in ball.items():
            field.setNumber(index, key, value)
        fields.append(index)
    if fields:
        background = field.add("Min")
        field.setNumbers(background, "FieldsList", fields)
        field.setAsBackgroundMesh(background)


def generate(config: dict, scale: float, path: Path, *, slip_evidence=None, plan_report=None, samples=None) -> tuple:
    """Mesh post-fragment CAD regions. Unassigned exterior walls use tags 3 or 14."""
    config = defaults(config)
    keys(config, ("type", "path", "size", "volumes", "surfaces"),
         ("refinement_balls", "surface_slip", "algorithm", "threads", "near_wall", "kernel", "optimize_netgen",
          "boundary_layer", "native_delaunay", *cad_plan.CONTROLS))
    if config.get("kernel", "python") not in ("python", "native"):
        raise ValueError("CAD kernel must be python or native")
    if "surface_slip" in config:
        from .cad_slip import settings

        settings(config["surface_slip"])
    if config["type"] != "cad" or not isinstance(config["path"], str) or not config["path"]:
        raise ValueError("expected geometry type 'cad' with a path")
    scale = number(scale, "scale")
    size = number(config["size"], "cad.size")
    regions = _assignments(config["volumes"], "volumes")
    tags = _assignments(config["surfaces"], "surfaces")
    balls = list(_balls(config.get("refinement_balls", []), size))
    options = {
        **meshing_options(config),
        "Mesh.MeshSizeMin": min((b["VIn"] for b in balls), default=size),
        "Mesh.MeshSizeMax": size,
        "Mesh.MeshSizeFactor": 1,
        "Mesh.MeshSizeFromPoints": 0,
        "Mesh.MeshSizeFromCurvature": 0,
        "Mesh.MeshSizeExtendFromBoundary": 0,
        "Mesh.ElementOrder": 1,
        "Mesh.RecombineAll": 0,
    }
    if "optimize_netgen" in config:
        if type(config["optimize_netgen"]) is not bool:
            raise ValueError("cad.optimize_netgen must be a boolean")
        options["Mesh.OptimizeNetgen"] = int(config["optimize_netgen"])
        if config["optimize_netgen"]:
            options["Mesh.OptimizeThreshold"] = 0.5
    if "boundary_layer" in config or cad_plan.enabled(config):
        from . import cad_layers

        cad_plan.validate(config)
        profiles = cad_layers.settings(config)[0] if "boundary_layer" in config else []
        plan_report = {} if plan_report is None else plan_report
        surface_options = options.copy()
        surface_options["Mesh.MeshSizeMin"] = min(
            options["Mesh.MeshSizeMin"], config.get("auto_size", {}).get("min_size", size),
            *(p.get("size", size) for p, _ in profiles)
        )
        with _model(Path(path), scale, surface_options) as model:
            exterior = _classify(model, regions, tags)
            surfaces, changes = cad_plan.surfaces(
                model, config, regions, exterior, balls, profiles, plan_report
            )
            if samples is not None:
                samples.prepare(model, surfaces, profiles, scale)
        if "boundary_layer" not in config:
            return cad_plan.plain(surfaces, config, scale, options, balls, changes, plan_report)
        return cad_layers.generate(surfaces, config, scale, options, balls, changes, plan_report)
    if "near_wall" in config:
        if options["Mesh.Algorithm3D"] not in (1, 11):
            raise ValueError("near_wall requires the CAD delaunay or pdel3d algorithm")
        near = config["near_wall"]
        keys(near, ("size", "thickness"), ("transition", "surfaces"))
        options["Mesh.MeshSizeMin"] = min(options["Mesh.MeshSizeMin"], number(near["size"], "near_wall.size"))
    with _model(Path(path), scale, options) as model:
        exterior = _classify(model, regions, tags)
        if config["algorithm"] == "tetgen":
            from . import cad_tetgen

            return cad_tetgen.generate(model, regions, exterior, size, scale)
        fields = []
        if "near_wall" in config:
            fields.append(_near_wall(model, config["near_wall"], regions, size))
        _background(model, balls, fields)
        model.mesh.generate(3)
        data = _extract(model.mesh, regions, exterior, scale, native=config.get("kernel") == "native")
        if "surface_slip" in config:
            from .cad_slip import apply_cad

            return apply_cad(model, data, exterior, scale, config["surface_slip"], slip_evidence)
        return data
