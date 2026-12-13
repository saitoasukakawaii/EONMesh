"""Opt-in CAD-constrained Tet4 surface relocation; no change to connectivity.

The geometry provider and the quality acceptance are separate. Only nodes
classified on the interior of a selected exterior CAD face may move.
"""
import numpy as np

from .config import keys, number
from .quality import _metrics, analyze
from .repair import _dominates


def settings(cfg):
    keys(cfg, ("surfaces",), ("passes", "max_moves", "step_fraction",
                             "min_relative_volume", "volume_tolerance", "cad_tolerance"))
    surfaces = cfg["surfaces"]
    if (not isinstance(surfaces, list) or not surfaces
            or any(type(tag) is not int or tag <= 0 for tag in surfaces)
            or len(set(surfaces)) != len(surfaces)):
        raise ValueError("surface_slip.surfaces requires distinct positive CAD face IDs")
    passes, moves = cfg.get("passes", 2), cfg.get("max_moves", 2000)
    if type(passes) is not int or not 1 <= passes <= 20:
        raise ValueError("surface_slip.passes must be an integer in [1,20]")
    if type(moves) is not int or not 1 <= moves <= 100000:
        raise ValueError("surface_slip.max_moves must be an integer in [1,100000]")
    p = dict(surfaces=sorted(surfaces), passes=passes, max_moves=moves)
    for name, default, upper in (("step_fraction", .25, .5),
                                 ("min_relative_volume", .05, 1.),
                                 ("volume_tolerance", .005, .05)):
        p[name] = number(cfg.get(name, default), "surface_slip."+name)
        if p[name] > upper:
            raise ValueError("surface_slip."+name+" exceeds its limit")
    p["cad_tolerance"] = number(cfg.get("cad_tolerance", 1e-6), "surface_slip.cad_tolerance")
    return p


def _projection(project, face, point):
    q, normal = project(face, point)
    q, normal = np.asarray(q, dtype=float), np.asarray(normal, dtype=float)
    if q.shape != (3,) or normal.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(normal).all():
        raise ValueError("invalid CAD projection or normal")
    length = np.linalg.norm(normal)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("invalid CAD surface normal")
    return q, normal/length


def _eligible(cells, regions, analysis, patches, npoints, selected):
    exterior = set(analysis.faces[analysis.neighbors < 0].ravel())
    interface = set(analysis.faces[analysis.neighbors >= 0].ravel())
    if any(not isinstance(a, (int, np.integer)) or isinstance(a, bool)
           or not 0 <= a < npoints or face not in selected or a not in exterior
           for a, face in patches.items()):
        raise ValueError("invalid exterior CAD node classification")
    flat = cells.ravel()
    order = np.argsort(flat, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(flat, minlength=npoints))]
    free = {}
    for a, face in patches.items():
        star = order[offsets[a]:offsets[a+1]]//4
        # Material junctions with only an edge or a vertex in common are
        # locked as well as ordinary two-sided interface triangles.
        if a not in interface and len(np.unique(regions[star])) == 1:
            free[a] = face
    return free, order, offsets


def relocate(points, cells, regions, patches, project, cfg, *, scale):
    """Return new points, independent Analysis and a receipt.

    Coordinates are metres; the provider projects to the assigned trimmed
    face and returns its local normal. CAD tolerance is in input CAD units.
    A failed projection never changes a node; bad source classification or
    a failed final independent acceptance aborts the whole operation.
    """
    p = settings(cfg)
    tolerance = p["cad_tolerance"]*number(scale, "CAD scale")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid scaled CAD tolerance")
    base = np.asarray(points, dtype=float)
    cells, regions = np.asarray(cells), np.asarray(regions)
    initial = analyze(base, cells, regions)
    x = base.copy()
    free, order, offsets = _eligible(cells, regions, initial, patches, len(x), p["surfaces"])
    # Record the source face normals and per-node exterior triangle incidence.
    # The local acceptance forbids any face flipping relative to the source.
    exterior = initial.faces[initial.neighbors < 0]
    tri = base[exterior]
    normals = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    face_stars = {a: [] for a in free}
    for i, face in enumerate(exterior):
        for a in face:
            if a in face_stars:
                face_stars[a].append(i)
    volumes, ratios = initial.volumes.copy(), initial.mean_ratio.copy()
    totals = {int(r): float(volumes[regions == r].sum()) for r in np.unique(regions)}
    changes = dict.fromkeys(totals, 0.)
    attempted = accepted = rejected_projection = passes = 0
    for _ in range(p["passes"]):
        if attempted >= p["max_moves"] or not free:
            break
        passes += 1
        progress = 0
        priority = []
        for a in free:
            star = order[offsets[a]:offsets[a+1]]//4
            priority.append((float(ratios[star].min()), int(a)))
        for _, a in sorted(priority):
            if attempted >= p["max_moves"]:
                break
            attempted += 1
            star = order[offsets[a]:offsets[a+1]]//4
            ids, local = np.unique(cells[star].ravel(), return_inverse=True)
            local = local.reshape(-1, 4)
            idx = int(np.searchsorted(ids, a))
            xyz = x[ids].copy()
            old = xyz[idx].copy()
            try:
                projected, normal = _projection(project, free[a], old)
            except ValueError:
                rejected_projection += 1
                continue
            if np.linalg.norm(old-projected) > tolerance:
                raise ValueError("source CAD node is not on its assigned face")
            neighbors = xyz[np.arange(len(ids)) != idx]
            radius = p["step_fraction"]*float(np.min(np.linalg.norm(neighbors-old, axis=1)))
            direction = neighbors.mean(axis=0)-old
            direction -= normal*np.dot(direction, normal)
            length = np.linalg.norm(direction)
            if not np.isfinite(radius) or not np.isfinite(length) or min(radius, length) <= tolerance:
                continue
            direction *= min(1., radius/length)
            face_ids = np.asarray(face_stars[a], dtype=np.intp)
            local_faces = np.searchsorted(ids, exterior[face_ids])
            old_normals = normals[face_ids]
            baseline = ratios[star].copy()
            region = int(regions[star[0]])
            for factor in (1., .5, .25, .125, .0625):
                try:
                    # Test an intermediate projected point as well as the
                    # endpoint to reduce jumps over a trimmed hole or seam.
                    mid, _ = _projection(project, free[a], old+.5*factor*direction)
                    trial, _ = _projection(project, free[a], old+factor*direction)
                except ValueError:
                    rejected_projection += 1
                    continue
                if (np.linalg.norm(mid-old) > radius*(1+1e-12)
                        or not tolerance < np.linalg.norm(trial-old) <= radius*(1+1e-12)):
                    continue
                xyz[idx] = trial
                vtx = xyz[local_faces]
                nn = np.cross(vtx[:,1]-vtx[:,0], vtx[:,2]-vtx[:,0])
                if np.any(np.einsum("ij,ij->i", nn, old_normals)
                          <= 1e-8*np.einsum("ij,ij->i", old_normals, old_normals)):
                    continue
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        v, q = _metrics(xyz, local)
                except (FloatingPointError, ValueError):
                    continue
                if (np.any(v < p["min_relative_volume"]*initial.volumes[star])
                        or q.min() <= baseline.min()+1e-12
                        or not _dominates(q, baseline, tolerance=1e-14)):
                    continue
                change = float((v-volumes[star]).sum())
                if abs(changes[region]+change) > p["volume_tolerance"]*totals[region]:
                    continue
                x[a], volumes[star], ratios[star] = trial, v, q
                changes[region] += change
                accepted += 1
                progress += 1
                break
        if not progress:
            break
    after = analyze(x, cells, regions)
    moved = np.flatnonzero(np.any(x != base, axis=1))
    if any(a not in free for a in moved):
        raise ValueError("CAD slip changed a locked node")
    if (not np.array_equal(initial.faces, after.faces)
            or np.any(after.volumes < p["min_relative_volume"]*initial.volumes)):
        raise ValueError("CAD slip violated topology or relative volume floor")
    for r in totals:
        mask = regions == r
        if (abs(float(after.volumes[mask].sum())-totals[r]) > p["volume_tolerance"]*totals[r]
                or not _dominates(after.mean_ratio[mask], initial.mean_ratio[mask])):
            raise ValueError("CAD slip degraded a material quality distribution or volume")
    for a in moved:
        projected, _ = _projection(project, free[a], x[a])
        if np.linalg.norm(projected-x[a]) > tolerance:
            raise ValueError("accepted CAD node failed independent surface readback")
    return x, after, {"format": 1, "settings": p, "eligible_nodes": len(free),
                      "attempted_moves": attempted, "accepted_moves": accepted,
                      "projection_rejections": rejected_projection, "passes_executed": passes,
                      "moved_nodes": len(moved), "before": initial.report, "after": after.report}
