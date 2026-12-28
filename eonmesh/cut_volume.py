"""Cartesian and nearest-site clipping of an existing conforming material complex."""

from pathlib import Path

import numpy as np

from . import mesh_archive, octree, voronoi_seeds
from .ale_regrid import _field
from .bundle_io import _hash
from .collision import check_intersections
from .poly_clip import Cutter, assemble, measures, unify
from .quality import analyze
from .schema import keys, load_json, number, vector
from .transform import _input


def settings(raw):
    keys(
        raw,
        ("method",),
        (
            "spacing_m",
            "origin_m",
            "sites_m",
            "site_count",
            "lloyd",
            "max_fragments",
            "max_plane_tests",
            "combine",
            "min_volume_m3",
            "max_cells",
            "merge_below_fraction",
            "simplify_traces",
            "octree",
        ),
    )
    cfg = dict(
        max_fragments=150000,
        max_plane_tests=1000000,
        combine=True,
        min_volume_m3=0.0,
        max_cells=100000,
    )
    cfg.update(raw)
    for k, limit in (
        ("max_fragments", 500000),
        ("max_plane_tests", 20000000),
        ("max_cells", 500000),
    ):
        if type(cfg[k]) is not int or not 1 <= cfg[k] <= limit:
            raise ValueError("invalid clipping budget")
    cfg["min_volume_m3"] = number(cfg["min_volume_m3"], "min_volume_m3", positive=False)
    if type(cfg["combine"]) is not bool or cfg["min_volume_m3"] < 0:
        raise ValueError("invalid cut-cell limits")
    if type(cfg.get("simplify_traces", False)) is not bool or (
        cfg.get("simplify_traces") and not cfg["combine"]
    ):
        raise ValueError("trace simplification requires combined cut cells")
    if "merge_below_fraction" in cfg:
        fraction = number(cfg["merge_below_fraction"], "merge_below_fraction")
        if fraction > 0.5 or not cfg["combine"] or cfg["method"] != "cartesian":
            raise ValueError("cut-cell merging needs a combined grid and a fraction in (0,0.5]")
    if cfg["method"] != "voronoi" and {"site_count", "lloyd"} & cfg.keys():
        raise ValueError("automatic sites require Voronoi clipping")
    if cfg["method"] != "octree" and "octree" in cfg:
        raise ValueError("octree options require method=octree")
    if cfg["method"] == "octree":
        if {"spacing_m", "origin_m", "sites_m"} & cfg.keys() or not cfg["combine"]:
            raise ValueError("octree requires a root cube and combined fragments")
        cfg["octree"] = octree.settings(cfg.get("octree", {}))
    elif cfg["method"] == "cartesian":
        if "sites_m" in cfg or "spacing_m" not in cfg:
            raise ValueError("Cartesian clipping requires spacing_m and no sites")
        h = cfg["spacing_m"]
        h = vector(h, "spacing_m") if isinstance(h, list) else np.full(3, number(h, "spacing_m"))
        if np.any(h <= 0):
            raise ValueError("expected positive grid spacing")
        cfg.update(
            spacing_m=h.tolist(),
            origin_m=vector(cfg.get("origin_m", [0.0, 0.0, 0.0]), "origin_m").tolist(),
        )
    elif cfg["method"] == "voronoi":
        if {"spacing_m", "origin_m"} & cfg.keys():
            raise ValueError("nearest-site clipping does not take grid spacing or origin")
        if "site_count" in cfg:
            n = cfg["site_count"]
            if "sites_m" in cfg or type(n) is not int or not 1 <= n <= 50000:
                raise ValueError("invalid automatic Voronoi site count")
            voronoi_seeds.settings(cfg.get("lloyd", {}), n)
            return cfg
        sites = np.asarray(cfg.get("sites_m"))
        if (
            sites.ndim != 2
            or sites.shape[1] != 3
            or not 1 <= len(sites) <= 50000
            or sites.dtype.kind not in "fiu"
            or not np.isfinite(sites).all()
            or len(np.unique(sites, axis=0)) != len(sites)
        ):
            raise ValueError("invalid or duplicate Voronoi sites")
        if "lloyd" in cfg:
            voronoi_seeds.settings(cfg["lloyd"], len(sites))
    else:
        raise ValueError("expected cartesian, octree or voronoi clipping")
    return cfg


def _grid(cutter, cfg):
    origin = np.asarray(cfg["origin_m"])
    spacing = np.asarray(cfg["spacing_m"])
    p = np.asarray(cutter.points)
    coords = (p - origin) / spacing
    if (
        not np.isfinite(coords).all()
        or abs(coords).max() > 1.0e10
        or spacing.min() < cutter.length * 1.0e-10
    ):
        raise ValueError("unresolved Cartesian coordinates")
    low, high = (
        np.floor(coords[cutter.cells].min(axis=1)).astype(np.int64),
        np.floor(coords[cutter.cells].max(axis=1)).astype(np.int64),
    )
    samples = 0
    parts = []
    parents = []
    bins = []
    for k in range(len(cutter.cells)):
        rows = [(cutter.tet(k), ())]
        for axis in range(3):
            normal = np.eye(3)[axis]
            divided = []
            for faces, key in rows:
                last = int(high[k, axis])
                for cut in range(int(low[k, axis]) + 1, last + 1):
                    samples += 1
                    if samples > cfg["max_plane_tests"]:
                        raise ValueError("Cartesian plane-test budget exceeded")
                    point = origin.copy()
                    point[axis] += cut * spacing[axis]
                    side, faces = cutter.split(faces, (axis, cut), point, normal)
                    if side:
                        divided.append((side, key + (cut - 1,)))
                        if len(parts) + len(divided) > cfg["max_fragments"]:
                            raise ValueError("Cartesian fragment budget exceeded")
                    if not faces:
                        break
                if faces:
                    divided.append((faces, key + (last,)))
                if len(parts) + len(divided) > cfg["max_fragments"]:
                    raise ValueError("Cartesian fragment budget exceeded")
            rows = divided
        for f, ijk in rows:
            parts.append(f)
            parents.append(k)
            bins.append(ijk)
    return parts, np.asarray(parents), bins, samples


def _voronoi(cutter, cfg):
    from scipy.spatial import cKDTree

    sites = np.asarray(cfg["sites_m"], dtype=float)
    tree = cKDTree(sites)
    if len(sites) > 1 and tree.query(sites, k=2)[0][:, 1].min() < cutter.eps * 100:
        raise ValueError("near-coincident Voronoi seeds")
    x = np.asarray(cutter.points)[cutter.cells]
    centers = x.mean(axis=1)
    radii = np.linalg.norm(x - centers[:, None, :], axis=2).max(axis=1)
    # A site winning inside a tet lies within d(nearest,center) + twice
    # the enclosing radius. More distant sites cannot intersect this tet.
    bound = tree.query(centers, k=1)[0] + 2 * radii + cutter.eps * 4
    parts = []
    parents = []
    bins = []
    tests = 0
    for k, (point, radius) in enumerate(zip(centers, bound, strict=True)):
        ids = sorted(tree.query_ball_point(point, radius))
        for i in ids:
            poly = cutter.tet(k)
            for j in ids:
                if i == j:
                    continue
                tests += 1
                if tests > cfg["max_plane_tests"]:
                    raise ValueError("Voronoi plane-test budget exceeded")
                delta = sites[j] - sites[i]
                normal = delta / np.linalg.norm(delta)
                poly, _ = cutter.split(
                    poly, (min(i, j), max(i, j)), (sites[i] + sites[j]) / 2, normal
                )
                if not poly:
                    break
            if poly:
                if len(parts) >= cfg["max_fragments"]:
                    raise ValueError("Voronoi fragment budget exceeded")
                parts.append(poly)
                parents.append(k)
                bins.append(int(i))
    unify(cutter.points, parts, cutter.eps * 5)
    return parts, np.asarray(parents), bins, tests


def _transport(poly, parents, idx, vol, centers, p, t, r, oldvol, nodal, density):
    target = poly.fields["volumes"]
    region = poly.fields["regions"]
    errors = {}
    data = {}
    for name, raw, cell in (("MaterialP1", nodal, False), ("DensityP0", density, True)):
        if raw is None:
            continue
        values = _field(raw, len(t) if cell else len(p))
        v = values.reshape(len(values), -1)
        mean = v if cell else v[t].mean(axis=1)
        magnitude = abs(v) if cell else abs(v[t]).mean(axis=1)
        if cell:
            fragments = v[parents]
        else:
            X = p[t]
            local = np.linalg.inv(X[:, 1:] - X[:, :1])
            uvw = np.einsum("ki,kij->kj", centers - X[parents, 0], local[parents])
            basis = np.column_stack((1 - uvw.sum(axis=1), uvw))
            if basis.min() < -1.0e-8:
                raise ValueError("fragment centroid outside its parent")
            fragments = np.einsum("ij,ijk->ik", basis, v[t[parents]])
        result = np.zeros((len(target), v.shape[1]))
        np.add.at(result, idx, fragments * vol[:, None])
        result /= target[:, None]
        errors[name] = {}
        for tag in np.unique(r):
            i, j = r == tag, region == tag
            residual = np.abs(oldvol[i] @ mean[i] - target[j] @ result[j])
            relative = float(np.max(residual / np.maximum(oldvol[i] @ magnitude[i], 1e-300)))
            if not np.isfinite(relative) or relative > 2.0e-9:
                raise ValueError("cut-cell transfer lost material integral")
            errors[name][str(int(tag))] = relative
        data[name] = result.reshape(len(target), *values.shape[1:])
    return data, errors


def _agglomerate(obj, unit, threshold):
    """Merge only clipped polyhedra, preferring sufficient volume, then shared area."""
    a = obj.fields
    vols = a["volumes"].copy()
    root = np.arange(len(vols))
    protect = np.isclose(vols, unit, rtol=1e-9, atol=0) | np.array(
        [len(c) == 6 and all(len(f) == 4 for f in c) for c in obj.cells]
    )
    neighbors = [{} for _ in vols]
    for i, j, area in zip(a["owner"], a["neighbor"], a["areas"], strict=True):
        if j < 0 or a["regions"][i] != a["regions"][j] or protect[i] or protect[j]:
            continue
        neighbors[i][j] = neighbors[j][i] = neighbors[i].get(j, 0.0) + area
    for k in np.argsort(vols, kind="stable"):
        while root[k] == k and vols[k] < threshold * unit:
            options = neighbors[k]
            if not options:
                raise ValueError("isolated or protected cut cell below requested fraction")
            j = max(
                options,
                key=lambda i: (vols[k] + vols[i] >= threshold * unit, options[i], vols[i], -i),
            )
            neighbors[j].pop(k)
            for i, area in list(options.items()):
                if i != j:
                    neighbors[i].pop(k)
                    neighbors[j][i] = neighbors[i][j] = neighbors[j].get(i, 0.0) + area
            root[k] = j
            vols[j] += vols[k]
            k = j
    while np.any(root != root[root]):
        root = root[root]
    return root


def generate(p, t, r, labels, options, *, nodal=None, cell_density=None, site_weight=None):
    p, t, r, labels = map(np.asarray, (p, t, r, labels))
    a = analyze(p, t, r)
    cfg = settings(options)
    if (
        labels.shape != (len(a.faces),)
        or labels.dtype.kind not in "iu"
        or labels.min() < 1
        or len(t) > cfg["max_fragments"]
    ):
        raise ValueError("invalid cut-cell trace or size")
    p = p.astype(float)
    check_intersections(p, a.faces, context="cut-cell source")
    cutter = Cutter(p, t, a, labels)
    tree = cfg["method"] == "octree"
    cart = tree or cfg["method"] == "cartesian"
    optimize = bool({"site_count", "lloyd"} & cfg.keys())
    if site_weight is not None and not optimize:
        raise ValueError("site_weight requires automated or relaxed Voronoi sites")
    if tree:
        span = cfg["octree"]["size_m"]
        parts, parent, ids, tests, treeinfo = octree.partition(cutter, cfg)
    elif optimize:
        cutter, parts, parent, ids, tests, method_record, site_record = voronoi_seeds.partition(
            p, t, r, a, labels, cfg, _voronoi, site_weight
        )
    else:
        parts, parent, ids, tests = (_grid if cart else _voronoi)(cutter, cfg)
    x = np.asarray(cutter.points)
    vol, centers = measures(x, parts)
    coverage = float(
        np.max(abs(np.bincount(parent, weights=vol, minlength=len(t)) / a.volumes - 1))
    )
    if not np.isfinite(coverage) or coverage > 1.0e-9:
        raise ValueError("incomplete cut-cell source coverage")
    obj, first, index, unmerged = assemble(
        x, parts, parent, r, ids, combine=cfg["combine"], simplify=cfg.get("simplify_traces", False)
    )
    merged = "merge_below_fraction" in cfg
    if merged:
        unit = float(np.prod(cfg["spacing_m"]))
        before = len(first)
        initial_fraction = float(obj.fields["volumes"].min() / unit)
        groups = _agglomerate(obj, unit, cfg["merge_below_fraction"])
        old_keys = np.asarray(ids)[first]
        group_at_part = groups[index]
        if np.any(groups != np.arange(len(groups))):
            obj, first, index, rejected = assemble(
                x,
                parts,
                parent,
                r,
                group_at_part.tolist(),
                simplify=cfg.get("simplify_traces", False),
            )
            unmerged += rejected
        if obj.fields["volumes"].min() < (cfg["merge_below_fraction"] - 1.0e-12) * unit:
            raise ValueError("unable to meet cut-cell volume fraction without invalid topology")
    from .polyhedral import match_tet_domain

    match_tet_domain(obj, p, t, r, a, labels)
    target = obj.fields["volumes"]
    if len(target) > cfg["max_cells"] or target.min() < cfg["min_volume_m3"]:
        raise ValueError("cut-cell size or minimum volume limit failed")
    residual = float(np.max(abs(np.bincount(index, weights=vol) / target - 1)))
    if not np.isfinite(residual) or residual > 1.0e-8:
        raise ValueError("cut-cell target coverage differs")
    keys_ = np.asarray(ids)[first]
    fields, errors = _transport(
        obj, parent, index, vol, centers, p, t, r, a.volumes, nodal, cell_density
    )
    info = obj.summary()
    info.update(
        format=1,
        settings=cfg,
        plane_tests=tests,
        rejected_merges=unmerged,
        source_tetrahedra=len(t),
        fragments=len(parts),
        source_coverage_error=coverage,
        target_coverage_error=residual,
        regional_integral_error=errors,
    )
    if cart:
        if tree:
            depth = keys_[:, 0]
            keys_ = keys_[:, 1:]
            unit = (span / np.exp2(depth)) ** 3
            fields["Depth"] = depth
            info["octree"] = treeinfo
        else:
            unit = float(np.prod(cfg["spacing_m"]))
        if merged:
            keys_ = old_keys[group_at_part[first]]
            combos = np.unique(np.column_stack((index, ids)), axis=0)
            count = np.bincount(combos[:, 0], minlength=len(target))
            fields["BoxCount"] = count
            info.update(
                agglomerated=before - len(first), initial_min_cell_fraction=initial_fraction
            )
        else:
            count = np.ones(len(target), dtype=int)
        whole = np.isclose(target, unit, rtol=1.0e-10, atol=0) & (count == 1)
        regular = np.array([len(c) == 6 and all(len(f) == 4 for f in c) for c in obj.cells]) & whole
        fields.update(
            GridIJK=keys_, VolumeFraction=target / unit, RegularCore=regular.astype(np.int32)
        )
        info.update(
            regular_core=int(regular.sum()),
            full_grid_cells=int(whole.sum()),
            min_cell_fraction=float((target / unit).min()),
        )
        if (target > count * unit * (1 + 1.0e-9)).any():
            raise ValueError("cut volume exceeds its grid box")
    else:
        fields.update(SiteID=keys_)
        n = len(site_record["sites_m"]) if optimize else len(cfg["sites_m"])
        info["unused_sites"] = np.setdiff1d(np.arange(n), keys_).tolist()
        if optimize:
            info["lloyd"] = method_record
    arrays = dict(
        original=parent, cell=index, fragment_volumes=vol, fragment_centroids=centers, **fields
    )
    if optimize:
        arrays.update(site_record)
    if merged:
        arrays["fragment_grid_ijk"] = np.asarray(ids)
    return obj.views(fields), {"polyhedra.npz": obj.fields, "fragments.npz": arrays}, info


def _compute(source, cfg, fields):
    source = Path(source)
    digest = _hash(source / "manifest.json")
    p, t, r, _, labels, _ = _input(source)
    data = {}
    field_id = None
    if fields is not None:
        fields = Path(fields)
        field_id = _hash(fields)
        with np.load(fields, allow_pickle=False) as z:
            if not z.files or set(z.files) - {"nodal", "cell_density", "site_weight"}:
                raise ValueError(
                    "expected nodal, cell_density and/or site_weight in cut-cell fields"
                )
            data = dict(z)
    result = generate(p, t, r, labels, cfg, **data)
    if digest != _hash(source / "manifest.json") or (field_id and field_id != _hash(fields)):
        raise ValueError("cut-cell inputs changed")
    result[-1].update(source_manifest_sha256=digest, fields_sha256=field_id)
    return result


def export(source, options, out, fields=None):
    return mesh_archive.publish(out, "cut.json", *_compute(source, options, fields))


def verify(source, out, fields=None):
    cfg = load_json(Path(out) / "cut.json")["settings"]
    return mesh_archive.replay(out, "cut.json", *_compute(source, cfg, fields))
