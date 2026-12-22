"""Plan compliant CAD surfaces first and budget a direct Tet4 fill."""

import hashlib
import json
import math

import numpy as np

from .schema import EXTERIOR, WALL, keys, number

CONTROLS = ("auto_size", "virtual_topology", "target_tetrahedra")


def enabled(g):
    return g.get("type") == "cad" and (
        "native_delaunay" in g or any(key in g for key in CONTROLS)
    )


def target(g):
    raw = g["target_tetrahedra"]
    spec = {"count": raw} if type(raw) is int else raw
    keys(spec, ("count",), ("tolerance", "min_size", "max_attempts"))
    count = spec["count"]
    retries = spec.get("max_attempts", 2)
    tol = number(spec.get("tolerance", 0.08), "target tolerance", positive=False)
    lo = number(spec.get("min_size", g["size"] * 0.55), "target min_size")
    if (
        type(count) is not int
        or count < 1
        or not 0 <= tol < 1
        or lo > g["size"]
        or type(retries) is not int
        or not 1 <= retries <= 4
    ):
        raise ValueError("invalid target_tetrahedra count, tolerance, min_size or max_attempts")
    return count, tol, lo, retries


def validate(g):
    from . import cad_size, cad_virtual

    if not enabled(g):
        return
    if g.get("algorithm", "delaunay") not in ("delaunay", "pdel3d", "tetgen") or g.get("kernel", "python") != "python":
        raise ValueError("CAD planning requires Delaunay and the Python kernel")
    if "surface_slip" in g or "near_wall" in g:
        raise ValueError("CAD planning cannot combine with surface_slip or near_wall")
    if "native_delaunay" in g:
        from . import delaunay

        if g.get("algorithm", "delaunay") != "delaunay":
            raise ValueError("native_delaunay requires the native TetGen path with algorithm=delaunay")
        delaunay.settings(g)
    size = number(g.get("size"), "cad.size")
    if "virtual_topology" in g:
        cad_virtual.settings(g["virtual_topology"])
    if "auto_size" in g:
        cad_size.settings(g["auto_size"], size)
    if "target_tetrahedra" in g:
        target(g)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def surfaces(model, g, regions, exterior, balls, profiles, report):
    from . import cad, cad_layers, cad_patches, cad_size, cad_virtual

    fields = cad_patches.surface_fields(model, exterior, profiles)
    cad._background(model, balls, fields)
    data = cad_layers._surfaces(model, regions, exterior)
    limits = {}
    if "auto_size" in g or any("geodesic" in p and "size" in p for p, _ in profiles):
        extra, limits = cad_size.sizing_fields(model, data, g, profiles, report)
        if extra:
            model.mesh.clear()
            cad._background(model, [], fields + extra)
            data = cad_layers._surfaces(model, regions, exterior)
    _, t, _, entities = data
    report.update(recipe_sha256=_digest(g), source_triangles=len(t))
    changes = []
    if "virtual_topology" in g:
        h = np.full(len(data[0]), g["size"], dtype=float)
        if limits:
            np.minimum.at(h, t.ravel(), np.repeat([limits[i] for i in entities], 3))
        data, changes = cad_virtual.merge(data, g, h)
    report["surface_triangles"] = len(data[1])
    return data, changes


def record(report, changes, indices):
    # [physical surface, ordered ring with fan pivot first, source CAD IDs,
    #  projection slab width in recipe units]. IDs are 1-based like VolumeNodeID.
    report["released_nodes"] = len(changes)
    report["virtual_fans"] = [
        [tag, (indices[ring] + 1).tolist(), ids, width] for tag, ring, ids, width in changes
    ]


def _volume(points, tri):
    a, b, c = points[tri].transpose(1, 0, 2)
    base = points[np.unique(tri)].mean(axis=0)
    return abs(float(np.einsum("ij,ij->", a - base, np.cross(b - base, c - base)))) / 6


def fill(points, core, solid, options, balls, common, g, nlayer, report):
    if "native_delaunay" in g:
        from . import delaunay

        def _fill(points, core, solid, opts, balls, common):
            return delaunay.fill(points, core, solid, opts, common, g, report)
    elif g.get("algorithm") == "tetgen":
        from .cad_tetgen import fill as _fill
    else:
        from .cad_layers import _fill

    if "target_tetrahedra" not in g:
        return _fill(points, core, solid, options, balls, common)
    count, tol, low, attempts = target(g)
    high = float(g["size"])
    nfaces = len(core) + len(solid) + 2 * len(common)
    lower = (
        nlayer
        + math.ceil((len(core) + len(common)) / 4)
        + math.ceil((len(solid) + len(common)) / 4)
    )
    if lower > count * (1 + tol):
        raise ValueError(
            f"target_tetrahedra infeasible: at least {lower} required including {nlayer} layer cells"
        )
    v = _volume(points, np.vstack([core, common])) + _volume(
        points, np.vstack([solid, common[:, ::-1]])
    )
    # Approximate surface cost plus interior density. This predicts a first
    # trial, never acceptance. Always enforce the actual post-fill count.
    boundary_cost = 1.32 * nfaces
    demand = max(1, count - nlayer - boundary_cost)
    h = float(np.clip((4.25 * v / demand) ** (1 / 3), low, high))
    log = []
    for _ in range(attempts):
        opts = {
            **options,
            "Mesh.MeshSizeMin": min([h] + [b["VIn"] for b in balls]),
            "Mesh.MeshSizeMax": h,
        }
        xyz, tets, regions = _fill(points, core, solid, opts, balls, common)
        total = len(tets) + nlayer
        log.append(dict(size=h, tetrahedra=total))
        if abs(total - count) <= count * tol:
            report["budget"] = dict(
                count=count, tolerance=tol, layer_tetrahedra=nlayer, attempts=log, actual=total
            )
            return xyz, tets, regions
        if total > count:
            low = h
        else:
            high = h
        change = max(1, total - nlayer - boundary_cost) / demand
        step = float(np.clip(h * change ** (1 / 3), low, high))
        if abs(step - h) <= 1e-6 * h:
            step = (low + high) * 0.5
        if abs(step - h) <= 1e-8 * h:
            break
        h = step
    raise ValueError(
        f"target_tetrahedra {count} outside tolerance {tol}, attempted {log}. "
        "Adjust CAD size or the allowed volume size range"
    )


def plain(data, g, scale, options, balls, changes, report):
    from .cad_layers import _oriented
    from .collision import check_intersections

    p, t, b, _ = data
    used, idx = np.unique(t, return_inverse=True)
    remap = np.full(len(p), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    record(report, changes, remap)
    p = p[used]
    t = idx.reshape(-1, 3)
    wall = b == WALL
    solid = np.isin(b, [11, 12, EXTERIOR])
    fluid = ~solid & ~wall
    f = _oriented(p, t[~solid])
    s = _oriented(p, t[~fluid])
    check_intersections(p, t, context="planned CAD surfaces")
    xyz, cells, regions = fill(
        p, f[fluid[~solid]], s[solid[~fluid]], options, balls, f[wall[~solid]], g, 0, report
    )
    boundary = dict(zip(map(tuple, np.sort(t[~wall], axis=1).tolist()), b[~wall].tolist()))
    return xyz * scale, cells, regions, boundary


def verify(report, g, a, tags, regions, layer):
    validate(g)
    if report.get("recipe_sha256") != _digest(g):
        raise ValueError("CAD plan recipe mismatch")
    if "native_delaunay" in g:
        from . import delaunay

        delaunay.verify(report, g, regions, layer)
    elif "native_delaunay" in report:
        raise ValueError("unexpected native Delaunay evidence")
    fans = report["virtual_fans"]
    strips = 0 if layer is None else int(((a.neighbors < 0) & (layer[a.owners] > 0)).sum())
    if report["surface_triangles"] != len(a.faces) - strips:
        raise ValueError("CAD plan does not match exported surface count")
    if fans and "virtual_topology" not in g:
        raise ValueError("unexpected virtual CAD topology")
    removed = report["source_triangles"] - report["surface_triangles"]
    if report["released_nodes"] != len(fans) or removed != 2 * len(fans):
        raise ValueError("inconsistent virtual topology counts")
    if "auto_size" in g:
        r = report["auto_size"]
        if not (
            0 < r["min_gap"]
            and 0 <= r["refined_faces"] <= r["cad_faces"]
            and g["auto_size"]["min_size"]
            <= r["min_size"]
            <= r["median_size"]
            <= r["max_size"]
            <= g["size"]
        ):
            raise ValueError("invalid automatic CAD size statistics")
    if fans:
        spec = g["virtual_topology"]
        protected = set(spec.get("protect", []))
        actual = {tuple(f): tag for f, tag in zip(np.sort(a.faces + 1, axis=1).tolist(), tags)}
        for tag, ring, ids, width in fans:
            if (
                tag not in (WALL, EXTERIOR)
                or len(ring) < 4
                or len(set(ring)) != len(ring)
                or len(set(ids)) < 2
                or protected.intersection(ids)
                or not 0 <= width <= spec["deviation"]
            ):
                raise ValueError("invalid virtual CAD ring or source faces")
            for u, v in zip(ring[1:-1], ring[2:]):
                if actual.pop(tuple(sorted((ring[0], u, v))), None) != tag:
                    raise ValueError("virtual CAD triangulation changed")
    if "target_tetrahedra" in g:
        goal, tol, low, attempts = target(g)
        budget = report["budget"]
        log = budget["attempts"]
        nl = 0 if layer is None else int((layer > 0).sum())
        if (
            not 1 <= len(log) <= attempts
            or budget["count"] != goal
            or budget["tolerance"] != tol
            or budget["layer_tetrahedra"] != nl
            or budget["actual"] != len(regions)
            or log[-1]["tetrahedra"] != len(regions)
            or abs(len(regions) - goal) > goal * tol
            or any(not low <= row["size"] <= g["size"] for row in log)
            or any(abs(row["tetrahedra"] - goal) <= goal * tol for row in log[:-1])
        ):
            raise ValueError("inconsistent total Tet4 budget")
