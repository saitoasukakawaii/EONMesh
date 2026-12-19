"""Opt-in CAD-constrained Tet4 surface relocation; no change to connectivity.

The geometry provider and the quality acceptance are separate. Only nodes
classified on the interior of a selected exterior CAD face may move.
"""
import numpy as np

from .schema import keys, number
from .quality import _metrics, analyze
from .repair import _dominates


def settings(cfg):
    keys(cfg, ("surfaces",), ("passes", "max_moves", "step_fraction",
                             "min_relative_volume", "volume_tolerance", "cad_tolerance", "feature_guard"))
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
    if "feature_guard" in cfg:
        from .cad_feature_guard import settings as feature_settings

        p["feature_guard"] = feature_settings(cfg["feature_guard"])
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


def relocate(points, cells, regions, patches, project, cfg, *, scale, physical_tags=None):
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
    candidates = tuple(free)
    if "feature_guard" in p:
        from .cad_feature_guard import source_features

        source = source_features(base, initial, physical_tags, p["feature_guard"])
        fixed = set(source["protected_nodes"].tolist())
        free = {a: face for a, face in free.items() if a not in fixed}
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
    receipt = {"format": 1, "settings": p, "eligible_nodes": len(free),
               "attempted_moves": attempted, "accepted_moves": accepted,
               "projection_rejections": rejected_projection, "passes_executed": passes,
               "moved_nodes": len(moved), "before": initial.report, "after": after.report}
    if "feature_guard" in p:
        from .cad_feature_guard import audit

        receipt["feature_guard"] = audit(base, x, initial, physical_tags,
                                         p["feature_guard"], candidates)
    return x, after, receipt


def cad_projection(model, surfaces, scale, cad_tolerance):
    """Closest point on the assigned trimmed OCC face, not on its extension."""
    curves = {face: [abs(tag) for dim, tag in model.getBoundary(
        [(2, face)], combined=False, oriented=False, recursive=False) if dim == 1]
        for face in surfaces}

    def project(face, point):
        try:
            coord = np.asarray(point, dtype=float)/scale
            closest, _ = model.getClosestPoint(2, face, coord)
            closest = np.asarray(closest, dtype=float)
            if closest.shape != (3,) or not np.isfinite(closest).all():
                raise ValueError("invalid OCC closest point")
            # Reconstruct parametrization explicitly; the closest point can
            # belong to the underlying untrimmed surface.
            uv = np.asarray(model.getParametrization(2, face, closest), dtype=float)
            if uv.shape != (2,) or not np.isfinite(uv).all() or model.isInside(
                    2, face, uv, parametric=True) != 1:
                raise ValueError("projection outside trimmed CAD face")
            value = np.asarray(model.getValue(2, face, uv), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all() or np.linalg.norm(
                    value-closest) > cad_tolerance:
                raise ValueError("CAD parameter readback mismatch")
            # Do not slide across a CAD edge (even when both adjoining
            # surfaces have the same physical tag). Unsupported queries
            # fail closed rather than dropping the constraint.
            for curve in curves[face]:
                edge, _ = model.getClosestPoint(1, curve, value)
                edge = np.asarray(edge, dtype=float)
                if edge.shape != (3,) or not np.isfinite(edge).all() or np.linalg.norm(
                        edge-value) <= cad_tolerance:
                    raise ValueError("CAD projection touches a feature curve")
            return value*scale, model.getNormal(face, uv)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("OCC face projection failed") from exc

    return project


def apply_cad(model, data, exterior, scale, cfg, evidence=None):
    """Use exact mesh node classifications from the current Gmsh CAD model."""
    p = settings(cfg)
    if not set(p["surfaces"]) <= set(exterior):
        raise ValueError("surface_slip requires selected exterior CAD face IDs")
    points, cells, regions, boundary = data
    ids = np.sort(model.mesh.getNodes(returnParametricCoord=False)[0])
    if len(ids) != len(points) or len(np.unique(ids)) != len(ids):
        raise ValueError("CAD node identity mismatch")
    patches = {}
    for face in p["surfaces"]:
        interior_ids = model.mesh.getNodes(2, face, includeBoundary=False,
                                           returnParametricCoord=False)[0]
        indices = np.searchsorted(ids, interior_ids)
        if np.any(indices >= len(ids)) or not np.array_equal(ids[indices], interior_ids):
            raise ValueError("CAD surface references unknown mesh node")
        for a in indices:
            if int(a) in patches:
                raise ValueError("ambiguous CAD surface node identity")
            patches[int(a)] = face
    project = cad_projection(model, p["surfaces"], scale, p["cad_tolerance"])
    physical_tags = None
    if "feature_guard" in p:
        from .domains import label_faces

        physical_tags = label_faces(analyze(points, cells, regions), boundary)
    result, _, receipt = relocate(points, cells, regions, patches, project, p,
                                 scale=scale, physical_tags=physical_tags)
    if evidence is not None:
        classification = np.zeros(len(points), dtype=np.int64)
        for a, face in patches.items():
            classification[a] = face
        evidence.update(before=points.copy(), classification=classification, receipt=receipt)
        if physical_tags is not None:
            evidence["feature_tags"] = physical_tags.copy()
    return result, cells, regions, boundary


BEFORE = "cad_slip_before.vtu"
REPORT = "cad_slip.json"


def write(directory, evidence, cells, regions):
    import meshio

    from .bundle_io import _write_json
    blocks = [("tetra", cells)]
    fields = {"RegionID": [regions]}
    if "feature_guard" in evidence["receipt"]["settings"]:
        before = analyze(evidence["before"], cells, regions)
        tags = np.asarray(evidence["feature_tags"])
        if tags.shape != (len(before.faces),) or tags.dtype.kind not in "iu" or np.any(tags <= 0):
            raise ValueError("invalid CAD feature source tags")
        blocks.insert(0, ("triangle", before.faces))
        fields = {"RegionID": [np.zeros(len(tags), dtype=np.int64), regions],
                  "BoundaryID": [tags, np.zeros(len(cells), dtype=np.int64)]}
    meshio.write_points_cells(directory/BEFORE, evidence["before"], blocks,
                              cell_data=fields,
                              point_data={"CADSurfaceID": evidence["classification"]})
    _write_json(directory/REPORT, evidence["receipt"])


def verify(directory, points, cells, regions, cfg, *, physical_tags=None, layer=None):
    """Offline geometry acceptance; CAD trim membership requires original OCC model."""
    from .bundle_io import _consistent, _read
    from .schema import load_json

    p = settings(cfg)
    snapshot = _read(directory/BEFORE)
    guarded = "feature_guard" in p
    types = ["triangle", "tetra"] if guarded else ["tetra"]
    if ([b.type for b in snapshot.cells] != types
            or not np.array_equal(snapshot.cells[-1].data, cells)
            or not np.array_equal(snapshot.cell_data["RegionID"][-1], regions)
            or snapshot.points.shape != points.shape):
        raise ValueError("CAD slip changed topology or labels")
    old = snapshot.points
    classification = snapshot.point_data["CADSurfaceID"]
    if classification.shape != (len(points),) or classification.dtype.kind not in "iu" or np.any(
            classification < 0):
        raise ValueError("invalid CAD slip source classification")
    patches = {int(a): int(classification[a]) for a in np.flatnonzero(classification)}
    a, b = analyze(old, cells, regions), analyze(points, cells, regions)
    if layer is not None:
        from .direct import port_nodes

        expected = port_nodes(old, cells, layer, a, physical_tags, p["surfaces"])
        if patches != expected or not np.array_equal(points[:,0], old[:,0]):
            raise ValueError("direct port selection or axial plane changed")
    free, _, _ = _eligible(cells, regions, a, patches, len(points), p["surfaces"])
    feature_receipt = None
    if guarded:
        from .cad_feature_guard import audit, source_features

        source_tags = snapshot.cell_data["BoundaryID"][0]
        if (not np.array_equal(snapshot.cells[0].data, a.faces)
                or not np.array_equal(source_tags, physical_tags)
                or not np.array_equal(snapshot.cell_data["RegionID"][0], np.zeros(len(a.faces)))
                or not np.array_equal(snapshot.cell_data["BoundaryID"][1], np.zeros(len(cells)))):
            raise ValueError("CAD feature_guard source boundary identity or tags differ")
        feature_receipt = audit(old, points, a, source_tags, p["feature_guard"], tuple(free))
        fixed = set(source_features(old, a, source_tags, p["feature_guard"])["protected_nodes"].tolist())
        free = {i: face for i, face in free.items() if i not in fixed}
    moved = np.flatnonzero(np.any(old != points, axis=1))
    if any(i not in free for i in moved) or np.any(b.volumes < p["min_relative_volume"]*a.volumes):
        raise ValueError("CAD slip changed a fixed node or violated the relative volume floor")
    exterior = a.faces[a.neighbors < 0]
    u, v = old[exterior], points[exterior]
    nu = np.cross(u[:,1]-u[:,0], u[:,2]-u[:,0])
    nv = np.cross(v[:,1]-v[:,0], v[:,2]-v[:,0])
    if np.any(np.einsum("ij,ij->i", nu, nv) <= 1e-8*np.einsum("ij,ij->i", nu, nu)):
        raise ValueError("CAD slip reversed an exterior face")
    for r in np.unique(regions):
        mask = regions == r
        total = float(a.volumes[mask].sum())
        if (abs(float(b.volumes[mask].sum())-total) > p["volume_tolerance"]*total
                or not _dominates(b.mean_ratio[mask], a.mean_ratio[mask])):
            raise ValueError("CAD slip degraded material quality or volume")
    receipt = load_json(directory/REPORT)
    if (guarded and receipt.get("feature_guard") != feature_receipt
            or not guarded and "feature_guard" in receipt):
        raise ValueError("CAD feature_guard receipt disagrees with reconstructed features")
    counts = ("attempted_moves", "accepted_moves", "projection_rejections", "passes_executed")
    if (receipt.get("format") != 1 or receipt.get("settings") != p
            or receipt.get("eligible_nodes") != len(free) or receipt.get("moved_nodes") != len(moved)
            or any(type(receipt.get(k)) is not int or receipt[k] < 0 for k in counts)
            or not len(moved) <= receipt["accepted_moves"] <= receipt["attempted_moves"] <= p["max_moves"]
            or not receipt["passes_executed"] <= p["passes"]
            or not _consistent(receipt["before"], a.report)
            or not _consistent(receipt["after"], b.report)):
        raise ValueError("CAD slip receipt disagrees with independently reconstructed mesh")
