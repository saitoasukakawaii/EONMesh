"""Immutable interior 4-to-1 Tet4 coarsening bundles with lineage replay."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import _consistent, _hash, _write_json, build
from .cavity import admissible, oriented
from .config import keys, load_json, number
from .conservative_transfer import nested_geometry, restrict
from .domains import interface_pairs, split
from .interior_coarsen import _strict_interior, coarsen
from .quality import analyze
from .topology import audit_domains, source_components
from .derived import tet_recipe, check_recipe
from .transform import _input


def settings(config, npoints):
    keys(config, (), ("nodes", "protected_nodes", "min_quality", "max_operations"))
    def indices(value, name):
        if (not isinstance(value, list)
                or any(type(i) is not int or not 0 <= i < npoints for i in value)
                or len(set(value)) != len(value)):
            raise ValueError("invalid "+name)
        return sorted(value)
    nodes = config.get("nodes")
    if nodes is not None:
        nodes = indices(nodes, "candidate nodes")
    protected = indices(config.get("protected_nodes", []), "protected nodes")
    floor = number(config.get("min_quality", .05), "coarsening minimum quality")
    limit = config.get("max_operations", 1000)
    if floor > 1 or type(limit) is not int or not 1 <= limit <= 100000:
        raise ValueError("invalid coarsening controls")
    return dict(nodes=nodes, protected_nodes=protected,
                min_quality=floor, max_operations=limit)


def _face_identity(face):
    ids = tuple(map(int, face))
    k = ids.index(min(ids))
    return ids[k:]+ids[:k]


def _tagged_boundary(analysis, regions, tags, ids):
    return {_face_identity(face): (int(regions[a]), int(regions[b]) if b >= 0 else 0, int(tag))
            for face, a, b, tag in zip(ids[analysis.faces], analysis.owners,
                                       analysis.neighbors, tags)}


def _replay(data, cfg, operations, *, fluid_components=1):
    """Reconstruct selected disjoint stars, never rerun candidate selection."""
    x, t, r, before, tags, _ = data
    if (len(t) > 500000 or not isinstance(operations, list)
            or len(operations) > cfg["max_operations"]):
        raise ValueError("coarsening replay exceeds operation or mesh budget")
    protected = set(map(int, before.faces.ravel())) | set(cfg["protected_nodes"])
    allowed = None if cfg["nodes"] is None else set(cfg["nodes"])
    order = np.argsort(t.ravel(), kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(t.ravel().astype(np.intp), minlength=len(x)))]
    old_keys = {tuple(row) for row in np.sort(t, axis=1).tolist()}
    keep_cells = np.ones(len(t), dtype=bool)
    keep_points = np.ones(len(x), dtype=bool)
    occupied = set()
    replacements, labels, stars = [], [], []
    for op in operations:
        keys(op, ("node", "old_cells", "new_cell_original_ids", "min_gain"))
        node = op["node"]
        if (type(node) is not int or not 0 <= node < len(x) or node in protected
                or (allowed is not None and node not in allowed)):
            raise ValueError("coarsening removed protected or unselected node")
        star = np.sort(order[offsets[node]:offsets[node+1]]//4)
        if (len(star) != 4 or op["old_cells"] != star.tolist()
                or any(type(i) is not int for i in op["old_cells"])
                or len(np.unique(r[star])) != 1):
            raise ValueError("coarsening operation does not cover complete material star")
        old = t[star]
        verts = set(map(int, old.ravel()))
        outer = sorted(verts-{node})
        if len(outer) != 4 or verts & occupied or tuple(outer) in old_keys:
            raise ValueError("invalid or overlapping coarsening cavity")
        expected = {frozenset([node, *outer[:i], *outer[i+1:]]) for i in range(4)}
        if {frozenset(row) for row in old} != expected or not _strict_interior(x, node, outer):
            raise ValueError("coarsening star is not a strict simplex subdivision")
        new = oriented(x, [outer])
        if (op["new_cell_original_ids"] != new[0].tolist()
                or any(type(i) is not int for i in op["new_cell_original_ids"])):
            raise ValueError("coarsening replacement cell differs")
        gain = admissible(x, old, new, cfg["min_quality"])
        recorded = number(op["min_gain"], "recorded coarsening gain")
        if gain is None or not np.isclose(recorded, gain, rtol=1e-12, atol=0):
            raise ValueError("coarsening quality gain differs")
        occupied.update(verts)
        keep_cells[star] = False
        keep_points[node] = False
        replacements.append(new)
        labels.append(r[star[0]])
        stars.append(star)

    ids = np.flatnonzero(keep_points)
    inverse = np.full(len(x), -1, dtype=np.intp)
    inverse[ids] = np.arange(len(ids))
    raw = np.vstack((t[keep_cells], *replacements))
    if np.any(inverse[raw] < 0):
        raise ValueError("coarsening retains removed vertex")
    p, c = x[ids].copy(), inverse[raw]
    regions = np.r_[r[keep_cells], np.asarray(labels, dtype=r.dtype)]
    parent = np.empty(len(t), dtype=np.intp)
    parent[keep_cells] = np.arange(keep_cells.sum())
    for i, star in enumerate(stars, start=int(keep_cells.sum())):
        parent[star] = i
    after = analyze(p, c, regions)

    original = _tagged_boundary(before, r, tags, np.arange(len(x)))
    try:
        newtags = np.array([original[_face_identity(f)][2] for f in ids[after.faces]],
                           dtype=np.int64)
    except KeyError as exc:
        raise ValueError("coarsening changed oriented protected triangles") from exc
    if _tagged_boundary(after, regions, newtags, ids) != original:
        raise ValueError("coarsening changed physical boundary or interface tags")
    if before.report["regions"].keys() != after.report["regions"].keys():
        raise ValueError("coarsening changed material regions")
    for key, b in before.report["regions"].items():
        a = after.report["regions"][key]
        if (not np.isclose(a["volume"]["sum"], b["volume"]["sum"], rtol=1e-12, atol=0)
                or any(a["mean_ratio"][k]+1e-12 < b["mean_ratio"][k]
                       for k in ("min", "p05", "mean"))):
            raise ValueError("coarsening failed regional volume or quality guard")
    domains = split(p, c, regions, after, newtags)
    if not audit_domains(domains, geometry=tet_recipe(fluid_components=fluid_components)["geometry"])["strict_pass"]:
        raise ValueError("coarsened mesh fails strict topology")
    if len(domains) == 2:
        interface_pairs(*domains)

    # The original fine cells must form nested children of the returned
    # coarse cells, including unchanged cells. This proves geometry coverage
    # for subsequent conservative P0 restriction, not physical restart.
    coarse_volume, fine_volume = nested_geometry(p, c, regions, x, t, r, parent)
    return p, c, regions, after, newtags, ids, parent, coarse_volume, fine_volume


def _summary(data, result):
    return dict(input_points=len(data[0]), output_points=len(result[0]),
                input_tetrahedra=len(data[1]), output_tetrahedra=len(result[1]),
                before=data[3].report, after=result[3].report,
                boundary_preserved=True, nested_coverage_verified=True,
                coordinates_moved=False, restart_verified=False)


def export(source, destination, config):
    """Publish only an independently replayed, verified derived mesh directory."""
    source, dest = Path(source), Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    identity = _hash(source/"manifest.json")
    data = _input(source)
    cfg = settings(config, len(data[0]))
    selected = coarsen(*data[:3], **cfg)
    operations = selected.report["operations"]
    count = source_components(source)
    result = _replay(data, cfg, operations, fluid_components=count)
    p, c, r, a, tags, ids, parent, _, _ = result
    for actual, expected in zip((selected.points, selected.cells, selected.regions,
                                 selected.point_ids, selected.cell_map),
                                (p, c, r, ids, parent)):
        np.testing.assert_array_equal(actual, expected)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".eonmesh-coarsening-") as tmp:
        stage = Path(tmp)/"derived"
        stage.mkdir()
        ext = a.neighbors < 0
        np.savez_compressed(stage/"mesh.npz", format=np.array(1), points=p,
                            cells=c, regions=r, exterior_faces=a.faces[ext],
                            exterior_tags=tags[ext])
        np.savez_compressed(stage/"lineage.npz", point_ids=ids, cell_map=parent)
        recipe = tet_recipe(fluid_components=count)
        _write_json(stage/"recipe.json", recipe)
        build(stage/"recipe.json", stage/"mesh")
        report = dict(format=1, method="interior-4-to-1", settings=cfg,
                      source_manifest_sha256=identity, operations=operations,
                      mesh_npz_sha256=_hash(stage/"mesh.npz"),
                      lineage_sha256=_hash(stage/"lineage.npz"),
                      output_manifest_sha256=_hash(stage/"mesh"/"manifest.json"),
                      **_summary(data, result))
        _write_json(stage/"coarsening.json", report)
        verify(source, stage)
        if _hash(source/"manifest.json") != identity:
            raise ValueError("source changed during coarsening")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return report


def _verify(source, directory):
    source, directory = Path(source), Path(directory)
    identity = _hash(source/"manifest.json")
    data = _input(source)
    rec = load_json(directory/"coarsening.json")
    if (type(rec.get("format")) is not int or rec["format"] != 1
            or rec.get("method") != "interior-4-to-1"
            or rec.get("source_manifest_sha256") != identity
            or rec.get("mesh_npz_sha256") != _hash(directory/"mesh.npz")
            or rec.get("lineage_sha256") != _hash(directory/"lineage.npz")
            or rec.get("output_manifest_sha256") != _hash(directory/"mesh"/"manifest.json")):
        raise ValueError("coarsening provenance mismatch")
    cfg = settings(rec["settings"], len(data[0]))
    if cfg != rec["settings"]:
        raise ValueError("coarsening settings are not canonical")
    count = source_components(source)
    check_recipe(directory, fluid_components=count)
    result = _replay(data, cfg, rec["operations"], fluid_components=count)
    p, c, r, a, tags, ids, parent, _, _ = result
    with np.load(directory/"lineage.npz", allow_pickle=False) as f:
        if (set(f.files) != {"point_ids", "cell_map"}
                or f["point_ids"].dtype.kind not in "iu"
                or f["cell_map"].dtype.kind not in "iu"
                or not np.array_equal(f["point_ids"], ids)
                or not np.array_equal(f["cell_map"], parent)):
            raise ValueError("coarsening lineage differs from replay")
    actual = _input(directory/"mesh")
    if any(not np.array_equal(u, v) for u, v in
           zip((actual[0], actual[1], actual[2], actual[4]), (p, c, r, tags))):
        raise ValueError("published coarse mesh differs from replay")
    ext = a.neighbors < 0
    with np.load(directory/"mesh.npz", allow_pickle=False) as f:
        expected = dict(format=np.array(1), points=p, cells=c, regions=r,
                        exterior_faces=a.faces[ext], exterior_tags=tags[ext])
        if set(f.files) != set(expected) or any(
                not np.array_equal(f[k], v) for k, v in expected.items()):
            raise ValueError("coarsening exchange NPZ differs from replay")
    if load_json(directory/"mesh"/"manifest.json")["source_sha256"] != rec["mesh_npz_sha256"]:
        raise ValueError("coarsening source NPZ not bound to mesh manifest")
    expected_report = dict(format=1, method="interior-4-to-1", settings=cfg,
                           source_manifest_sha256=identity, operations=rec["operations"],
                           mesh_npz_sha256=rec["mesh_npz_sha256"], lineage_sha256=rec["lineage_sha256"],
                           output_manifest_sha256=rec["output_manifest_sha256"], **_summary(data, result))
    if not _consistent(rec, expected_report) or _hash(source/"manifest.json") != identity:
        raise ValueError("coarsening report differs from replay or source changed")
    return rec, result


def verify(source, directory):
    """Validate source binding, operations, exported mesh and every lineage ID."""
    return _verify(source, directory)[0]


def restrict_cell_averages(source, directory, values):
    """Conservatively restrict scalar/component P0 data in original cell order.

    Input values are caller-supplied averages; no native state or time
    history is interpreted. Each coarse cell's integral is checked.
    """
    _, result = _verify(source, directory)
    parent, coarse_volume, fine_volume = result[-3:]
    return restrict(values, parent, coarse_volume, fine_volume)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("export")
    create.add_argument("source", type=Path)
    create.add_argument("out", type=Path)
    create.add_argument("--settings", type=Path, required=True)
    audit = sub.add_parser("check")
    audit.add_argument("source", type=Path)
    audit.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "export":
        report = export(args.source, args.out, load_json(args.settings))
    else:
        report = verify(args.source, args.out)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
