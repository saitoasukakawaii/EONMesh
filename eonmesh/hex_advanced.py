"""High-level Hex8 operations. Protect the full wall stack and every zone interface."""

from __future__ import annotations

import json

import numpy as np

from . import hex_bundle as hb
from . import hex_guard, hex_ogrid, hex_singular
from . import hex_layers as hl
from . import hex_topology as ht
from . import hex_variational as hv
from .centerline_hex import split_quads
from .collision import check_intersections
from .hex_sections import Section

METHODS = (*hv.METHODS, "multigrid", "topology", "singular")


def constraints(args, zones=None, selected=None):
    """Lock ports, all layer vertices, inter-zone seams, and inactive vertices."""
    v, c, layer, f, _ = args
    if selected is None:
        free = np.ones(len(v), bool)
    else:
        free = np.zeros(len(v), bool)
        free[c[ht.selection(selected, len(c))]] = True
    free[f] = False
    # Chunk both label tests so preexisting multi-million-cell meshes fit.
    if zones is not None:
        z = np.asarray(zones)
        if z.shape != (len(c),) or z.dtype.kind not in "iu":
            raise ValueError("Invalid integer ZoneID field")
        ids = np.empty(len(v), z.dtype)
        for k in range(8):
            ids[c[:, k]] = z
    for i in range(0, len(c), 65536):
        s = slice(i, i + 65536)
        sub = c[s]
        free[sub[layer[s] > 0]] = False
        if zones is not None:
            free[sub[ids[sub] != z[s, None]]] = False
    return free


def _remap(mesh, zones, edit):
    v, _, layer, f, m = mesh
    mapping = np.full(len(v), -1, "i4")
    retained = edit.point_parent >= 0
    mapping[edit.point_parent[retained]] = np.flatnonzero(retained)
    faces = mapping[f]
    if faces.min() < 0 or not np.array_equal(edit.points[faces], v[f]):
        raise ValueError("Boundary changed during reconstruction")
    new = edit.points, edit.cells, layer[edit.cell_parent], faces, m
    return new, None if zones is None else np.asarray(zones)[edit.cell_parent]


def _integral(v, c, proposed, target, law, threads):
    if target is None:
        a = hv.audit(v, c, threads)
        targets = hv._targets(None, len(c), a[:, 1])
    else:
        targets = hv._targets(target, len(c), None)
    result = hv._evaluate(proposed, c, targets, law, np.zeros(len(c)), threads)
    if result is None:
        raise ValueError("Invalid integral after acceptance tests")
    return result[0]


def adapt(
    mesh,
    *,
    method="tmop",
    zones=None,
    selected=None,
    cavity=None,
    iterations=12,
    threads=1,
    levels=None,
    weight=None,
    target=None,
    guard="each",
    budget=250,
):
    """Return mesh, auxiliary output fields, and JSON-ready diagnostics.

    selected indexes core cells whose nodes can move. Every neighboring cell
    still participates in the objective and the independent acceptance tests.
    cavity is the exact ordered-independent cell set for a requested flip.
    """
    v, c, layer, f, m = mesh
    v, c = hv.arrays(v, c, threads)
    layer, f, m = map(np.asarray, (layer, f, m))
    if (
        method not in METHODS
        or guard not in ("each", "fsi", "positive")
        or type(iterations) is not int
        or not 0 <= iterations <= 1000
        or np.shape(layer) != (len(c),)
        or np.asarray(layer).dtype.kind not in "iu"
        or np.min(layer) < 0
        or m.ndim != 1
        or np.shape(f) != (len(m), 4)
        or not len(m)
        or np.asarray(f).dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Invalid method, mesh labels or adaptation controls")
    if cavity is not None and (method != "topology" or selected is not None):
        raise ValueError("Specify an exact cavity only with topology, without another selection")
    mesh = v, c, layer, f, m
    if zones is not None:
        zones = np.asarray(zones)
    if selected is not None:
        selected = ht.selection(selected, len(c))
        if (layer[selected] > 0).any():
            raise ValueError("Only core cells can be selected")
    free = constraints(mesh, zones, selected)
    info = dict(method=method, eligible_points=int(free.sum()), protected_layers=int(layer.max()))
    fields = {}
    if method in ("topology", "singular"):
        if levels is not None or weight is not None or target is not None:
            raise ValueError("Variational options require a variational method")
        net = hex_singular.network(v, c, f)
        info["network_before"] = net.describe(v)
        if cavity is None:
            edit = ht.reconstruct(
                v,
                c,
                faces=f,
                levels=layer,
                zones=zones,
                pinned=~free,
                selected=selected,
                objective="singular" if method == "singular" else "quality",
                budget=budget,
                steps=min(iterations, 12),
                net=net,
            )
        else:
            edit = ht.flip(v, c, cavity, levels=layer, zones=zones, pinned=~free, steps=iterations)
        info["reconstruction"] = edit.info
        mesh, zones = _remap(mesh, zones, edit)
        v, c, layer, f, m = mesh
        fields["SourceCellID"] = np.where(edit.changed, -1, edit.cell_parent).astype("i4")
        fields["TopologyChanged"] = edit.changed.astype("u1")
        if edit.changed.any():
            net = hex_singular.network(v, c, f)
            retained = edit.point_parent >= 0
            allowed = np.ones(len(v), bool)
            allowed[retained] = free[edit.point_parent[retained]]
            free = constraints(mesh, zones) & allowed
        if method == "singular":
            v, info["fairing"] = hex_singular.fair(
                v, c, net, free, levels=layer, iterations=iterations, mode=guard, threads=threads
            )
        info["network_after"] = net.describe(v)
        if (
            method == "singular"
            and info["network_after"]["irregularity"] > info["network_before"]["irregularity"]
        ):
            raise ValueError("Singular network irregularity increased")
    else:
        law = "tmop" if method == "multigrid" else method
        if levels is None:
            levels = 4 if method == "multigrid" else 1
        if method == "multigrid" and levels < 2:
            raise ValueError("Multigrid requires at least two requested levels")
        y, solve = hv.optimize(
            v,
            c,
            free,
            method=law,
            threads=threads,
            levels=levels,
            iterations=iterations,
            target=target,
            weight=weight,
        )
        new, accept = hex_guard.guard(v, y, c, layer, mode=guard, threads=threads)
        info.update(solve=solve, accept=accept)
        if "energy_before" in solve:
            use = free[c].any(1)
            W = None if target is None else np.asarray(target)
            if W is not None and W.shape == (len(c), 3, 3):
                W = W[use]
            value = _integral(v, c[use], new, W, hv._law(law, weight), threads)
            if value > solve["energy_before"]:
                accept["rollback"] = "energy"
                accept["accepted_nodes"] = 0
                for k in (
                    "new_fsi_pass",
                    "lost_fsi_pass",
                    "new_fsi_violations",
                    "new_general_violations",
                ):
                    if accept[k] is not None:
                        accept[k] = 0
                new = v
                value = solve["energy_before"]
            info["accepted_energy"] = value
        info["moved_points"] = int(np.any(v != new, axis=1).sum())
        v = new
    if zones is not None:
        fields["ZoneID"] = zones
    return (v, c, layer, f, m), fields, info


def inspect(mesh, design=None):
    """Independent whole-cell measurements and every internal wall interface."""
    v, c, layer, _, _ = mesh
    nodes, wall = hl.columns(c, layer)
    faces = split_quads(np.searchsorted(nodes[0], wall)).astype("i4")
    for k, row in enumerate(nodes):
        check_intersections(v[row], faces, f"interface {k}")
    result = hb.analyse(mesh, design)
    result[0]["checked_stack_surfaces"] = len(nodes)
    return result


def from_recipe(recipe, *, iterations=12, threads=1, levels=1):
    """Return directly swept mesh and metadata for ordered cross sections."""
    if not isinstance(recipe, dict) or "contours_mm" not in recipe:
        raise ValueError("Expected an object containing contours_mm")
    keys = {"first_mm", "growth", "layers", "tangent_mm"}
    extra = (
        set(recipe)
        - keys
        - {"contours_mm", "pitch_mm", "rings", "anchors", "penalty", "profile", "core_mm"}
    )
    if extra:
        raise ValueError("Unknown O-grid keys: " + ", ".join(sorted(extra)))
    try:
        profiles = {
            "regular": (0.9, hl.LayerDesign(0.18, 0.65, 1.25, 3)),
            "high-resolution": (0.65, hl.LayerDesign(0.09, 0.50, 1.2, 5)),
            None: (None, hl.LayerDesign()),
        }
        name = recipe.get("profile")
        if name not in profiles:
            raise ValueError("Unknown size profile")
        core, defaults = profiles[name]
        design = hl.LayerDesign(**{key: recipe.get(key, getattr(defaults, key)) for key in keys})
        rings = recipe.get("rings", 2)
        anchors = {int(i): Section(a, b, rings) for i, (a, b) in recipe.get("anchors", {}).items()}
        if len(anchors) != len(recipe.get("anchors", {})):
            raise ValueError("Duplicate anchor indices")
        mesh, _, info = hex_ogrid.rebuild(
            recipe["contours_mm"],
            design=design,
            rings=rings,
            pitch_mm=recipe.get("pitch_mm"),
            core_mm=recipe.get("core_mm", core),
            anchors=anchors,
            penalty=recipe.get("penalty", 0.12),
            iterations=iterations,
            threads=threads,
            levels=levels,
        )
    except (TypeError, AttributeError) as exc:
        raise ValueError("Invalid O-grid recipe or anchor table") from exc
    info["profile"] = name
    return mesh, design, info


def run_cli(args):
    if args.out.exists():
        raise ValueError("Select a new output directory")
    if args.command == "rebuild-ogrid":
        from .config import load_json

        mesh, design, info = from_recipe(
            load_json(args.recipe),
            iterations=args.iterations,
            threads=args.threads,
            levels=1 if args.mg_levels is None else args.mg_levels,
        )
        meta = dict(
            reconstruction=info,
            solid=False,
            tetrahedral_subdivision=False,
            method="adaptive O-grid",
            design=vars(design),
        )
        analysis = inspect(mesh, design)
        if info["profile"]:
            from .hex_fit import HIGH_RESOLUTION, REGULAR

            window = REGULAR if info["profile"] == "regular" else HIGH_RESOLUTION
            analysis[0]["size_window"] = window.evaluate(mesh, analysis[1])
        return hb.export(args.out, mesh, analysis, metadata=meta)
    import meshio

    if args.budget is not None and (
        args.method not in ("singular", "topology") or args.flip is not None
    ):
        raise ValueError("Budget is for automatic reconstruction")
    data, audit, hashes = hb.read(args.source)
    record = json.loads((args.source / "quality.json").read_text("utf8"))
    stored = record.get("sizing", {}).get("target", {})
    keys = ("first_mm", "tangent_mm", "growth", "layers")
    design = (
        hl.LayerDesign(**{k: stored[k] for k in keys}) if all(k in stored for k in keys) else None
    )
    labels = meshio.read(args.source / "fluid.vtu").cell_data.get("ZoneID")
    if labels is not None and (len(labels) != 1 or labels[0].shape != (len(data[1]),)):
        raise ValueError("Invalid ZoneID field")
    zones = None if labels is None else labels[0]
    selected = args.cells
    if args.zone is not None:
        if zones is None:
            raise ValueError("Missing ZoneID data")
        selected = np.flatnonzero((zones == args.zone) & (data[2] == 0))
        if not len(selected):
            raise ValueError("No core cells in requested zone")
    if selected is not None:
        selected = ht.selection(selected, len(data[1]))
        if np.any(data[2][selected] != 0):
            raise ValueError("Only core cells can be selected")
    W = None
    if args.target_mm is not None:
        if not np.isfinite(args.target_mm) or args.target_mm <= 0:
            raise ValueError("Expected a finite positive length")
        W = args.target_mm * np.eye(3)
    if args.target_matrix is not None:
        W = np.load(args.target_matrix, allow_pickle=False)
        if not isinstance(W, np.ndarray):
            W.close()
            raise ValueError("Expected a .npy array")
    mesh, fields, info = adapt(
        data,
        method=args.method,
        selected=selected,
        zones=zones,
        cavity=args.flip,
        levels=args.mg_levels,
        weight=args.weight,
        target=W,
        guard=args.guard,
        budget=250 if args.budget is None else args.budget,
        iterations=args.iterations,
        threads=args.threads,
    )
    analysis = inspect(mesh, design)
    if not np.isclose(audit[:, 1].sum(), analysis[1][:, 1].sum(), rtol=2.0e-10, atol=0.0):
        raise ValueError("Fluid volume changed")
    meta = dict(
        source_sha256=hashes,
        optimization=info,
        zone=args.zone,
        target_mm=args.target_mm,
        guard=args.guard,
    )
    if args.target_matrix is not None:
        from .centerline_hex import sha

        meta["target_matrix_sha256"] = sha(args.target_matrix)
    for k in ("zones", "solid", "tetrahedral_subdivision"):
        if k in record.get("metadata", {}):
            meta[k] = record["metadata"][k]
    return hb.export(args.out, mesh, analysis, metadata=meta, extra_fields=fields)
