"""Independent mixed Wedge6/Tet4 reconstruction of a surface layer bundle."""
import meshio
import numpy as np

from .hybrid import _QUAD, _TRI, _separate, _wedge_metrics
from .quality import _OUTWARD

FILES = ("fluid_prisms.npz", "layered.vtu", "layered_boundaries.vtu", "prisms.json")


def reconstruct(points, cells, regions, analysis, tags, cfg, wedges, groups, *, scale=None, feedback=None):
    w, g = np.asarray(wedges), np.asarray(groups)
    if (w.ndim != 2 or w.shape[1] != 6 or not len(w) or w.dtype.kind not in "iu"
            or g.shape != (len(w), 3) or g.dtype.kind not in "iu"
            or w.min() < 0 or w.max() >= len(points) or g.min() < 0 or g.max() >= len(cells)
            or len(np.unique(g)) != g.size or np.any(regions[g] != 10)
            or np.any(np.diff(np.sort(w, axis=1), axis=1) == 0)):
        raise ValueError("invalid fluid prism identities")
    adaptive = "adaptive_front" in cfg["boundary_layer"]
    expected_count = int(np.count_nonzero(tags == 3)) * cfg["boundary_layer"]["layers"]
    if not adaptive and len(w) != expected_count:
        raise ValueError("fluid prism count disagrees with wall and layer count")
    order = np.argsort(w[:, :3], axis=1)
    a, b, c = np.take_along_axis(w[:, :3], order, axis=1).T
    u, v, z = np.take_along_axis(w[:, 3:], order, axis=1).T
    expected = np.column_stack((a, b, c, z, a, v, b, z, a, u, v, z)).reshape(-1, 3, 4)
    if not np.array_equal(np.sort(expected, axis=2), np.sort(cells[g], axis=2)):
        raise ValueError("Wedge6 does not reconstruct original three-tet decomposition")
    from .layer_columns import audit_columns
    from .layer_thickness import audit as audit_thickness
    from .layer_thickness import enabled

    policy = cfg["boundary_layer"]
    thickness_report = None
    py = np.empty((0, 5), dtype=int)
    if adaptive:
        from .adaptive_front import replay

        layer = replay(points, cells, regions, analysis, tags, w, g, policy, scale, feedback)
        py = layer.pyramids
    elif "feedback_guard" in policy or "branch_repair" in policy:
        from .layer_feedback_bundle import verify as verify_feedback_bundle

        if feedback is None or scale is None:
            raise ValueError("feedback_guard requires source-bound feedback evidence and recipe scale")
        thickness_report = verify_feedback_bundle(points, cells, regions, analysis, tags, w, g,
                                                   policy, scale, feedback, move_caps="port_sizing" in cfg)
    elif feedback is not None:
        raise ValueError("unexpected feedback evidence in a legacy layer bundle")
    elif enabled(policy):
        if scale is None:
            raise ValueError("sampled or ratio-guarded layer audit requires recipe scale")
        thickness_report = audit_thickness(points, analysis.faces[tags == 3], w, policy, scale)
    else:
        # Preserve the legacy scalar bundle report and readback contract.
        audit_columns(points, w, layers=policy["layers"], growth=policy.get("growth", 1))
    jac, volumes = _wedge_metrics(points, w)
    keep = np.ones(len(cells), dtype=bool)
    keep[g] = False
    if len(py):
        keep[g.size:g.size+2*len(py)] = False
    sides = np.array([[0,1,4], [1,2,4], [2,3,4], [3,0,4]])
    tets, tr = cells[keep], regions[keep]
    tri, owner, interface = _separate(
        np.vstack((tets[:, _OUTWARD].reshape(-1, 3), w[:, _TRI].reshape(-1, 3), py[:, sides].reshape(-1, 3))),
        np.r_[np.repeat(tr, 4), np.full(2 * len(w) + 4 * len(py), 10)])
    quad, qr, unexpected = _separate(
        np.vstack((w[:, _QUAD].reshape(-1, 4), py[:, [0,3,2,1]])),
        np.full(3 * len(w) + len(py), 10))
    if len(unexpected):
        raise ValueError("unexpected quadrilateral material interface")
    original = {tuple(sorted(row)): (int(tag), int(regions[o]), int(n >= 0))
                for row, tag, o, n in zip(analysis.faces, tags, analysis.owners, analysis.neighbors)}
    def consume(face, region, shared):
        key = tuple(sorted(face))
        if key not in original:
            raise ValueError("mixed boundary does not match Tet4 companion")
        tag, owner, iface = original.pop(key)
        if owner != region or iface != shared:
            raise ValueError("mixed boundary owner or interface mismatch")
        return tag

    triangles = np.vstack((tri, interface))
    tri_regions = np.r_[owner, np.full(len(interface), 10)]
    tri_shared = np.r_[np.zeros(len(tri), dtype=int), np.ones(len(interface), dtype=int)]
    triangle_tags = [consume(face, region, shared) for face, region, shared in
                     zip(triangles, tri_regions, tri_shared)]
    quad_tags = []
    for q, region in zip(quad, qr):
        # Side quads are ordered as lower edge then reversed upper edge.
        x, y, z, v = q
        first, second = ((x, y, z), (x, z, v)) if x < y else ((x, y, v), (y, z, v))
        if adaptive and tuple(sorted(first)) not in original:
            first, second = ((x, y, v), (y, z, v)) if x < y else ((x, y, z), (x, z, v))
        tag = consume(first, region, 0)
        if consume(second, region, 0) != tag:
            raise ValueError("mixed quad combines distinct physical tags")
        quad_tags.append(tag)
    if original:
        raise ValueError("mixed boundary omitted Tet4 companion faces")
    volume = meshio.Mesh(points, [("tetra", tets), ("wedge", w)],
                         cell_data={"RegionID": [tr, np.full(len(w), 10)],
                                    "MinJacobian_m3": [6 * analysis.volumes[keep], jac],
                                    "Volume_m3": [analysis.volumes[keep], volumes]})
    boundary = meshio.Mesh(points, [("triangle", triangles), ("quad", quad)],
                           cell_data={"BoundaryID": [np.asarray(triangle_tags), np.asarray(quad_tags, dtype=int)],
                                      "OtherSideID": [13 * tri_shared, np.zeros(len(quad), dtype=int)],
                                      "OwnerRegion": [tri_regions, qr]})
    split_volume = float(analysis.volumes[g].sum())
    volume_sum = float(volumes.sum())
    report = {"fluid_wedges": len(w), "remaining_tetrahedra": len(tets),
              "min_wedge_jacobian_m3": float(jac.min()), "wedge_volume_m3": volume_sum,
              "split_tet_volume_m3": split_volume,
              "relative_wedge_vs_split_volume": volume_sum / split_volume - 1}
    if adaptive:
        report["adaptive_front"] = layer.report
        if len(py):
            from .pyramid_quality import pyramid5_metrics

            metrics = pyramid5_metrics(points, py)
            volume.cells.append(meshio.CellBlock("pyramid", py))
            volume.cell_data["RegionID"].append(np.full(len(py),10))
            volume.cell_data["Volume_m3"].append(metrics["volume"])
            length = np.max(np.abs(points[py]-points[py[:, :1]]), axis=(1,2))
            reduced = metrics["min_reduced_scaled_jacobian"] * length**3
            volume.cell_data["MinJacobian_m3"].append(reduced)
            report["min_pyramid_reduced_jacobian_m3"] = float(reduced.min())
            report["pyramid_volume_m3"] = float(metrics["volume"].sum())
        mixed_volume = sum(v.sum() for v in volume.cell_data["Volume_m3"])
        if not np.isclose(mixed_volume, analysis.volumes.sum(), rtol=1.e-8, atol=0):
            raise ValueError("adaptive mixed volume differs from Tet4 companion")
    if thickness_report is not None:
        report["prescribed_layer_thickness"] = thickness_report
    if "wall_spacing" in policy:
        from .layer_thickness import wall_targets
        from .layers import fractions
        from .wall_spacing import audit

        mask = np.asarray(triangle_tags) == 3
        wall = triangles[mask]
        if adaptive:
            from .wall_spacing import audit_front

            report["wall_spacing"], fields = audit_front(
                points * 1000, wall, layer, scale, policy.get("growth", 1), policy["wall_spacing"]
            )
        else:
            nodes, thickness, _ = wall_targets(points, wall, policy, scale)
            growth = policy.get("growth", 1)
            first = np.zeros(len(points))
            first[nodes] = thickness * scale * 1000 * fractions(policy["layers"], growth)[1]
            report["wall_spacing"], fields = audit(
                points * 1000, wall, w, policy["layers"], first, growth, policy["wall_spacing"]
            )
        for name, values in fields.items():
            data = np.full(len(triangles), -1, dtype=values.dtype)
            data[mask] = values
            boundary.cell_data[name] = [data, np.full(len(quad), -1, dtype=values.dtype)]
    return volume, boundary, report


def write(directory, points, cells, regions, analysis, tags, cfg, layout, *, scale=None):
    from .bundle_io import _write_json

    feedback = {k: v for k, v in layout.items() if k not in ("wedges", "tetra_ids")}
    v, b, r = reconstruct(points, cells, regions, analysis, tags, cfg,
                          layout["wedges"], layout["tetra_ids"], scale=scale,
                          feedback=feedback or None)
    np.savez_compressed(directory / FILES[0], **layout)
    meshio.write(directory / FILES[1], v)
    meshio.write(directory / FILES[2], b)
    _write_json(directory / FILES[3], r)


def verify(directory, points, cells, regions, analysis, tags, cfg, *, scale=None):
    from .bundle_io import _consistent, _read
    from .config import load_json
    from .partition import _same_mesh

    with np.load(directory / FILES[0], allow_pickle=False) as data:
        expected = {"wedges", "tetra_ids"}
        if {"feedback_guard", "branch_repair"} & cfg["boundary_layer"].keys():
            from .layer_feedback_bundle import FIELDS

            expected.update(FIELDS)
        if "adaptive_front" in cfg["boundary_layer"]:
            from .adaptive_front import FIELDS

            expected.update(FIELDS)
        if set(data.files) != expected:
            raise ValueError("invalid fluid prism NPZ")
        feedback = {k: data[k] for k in expected-{"wedges", "tetra_ids"}}
        v, b, r = reconstruct(points, cells, regions, analysis, tags, cfg,
                              data["wedges"], data["tetra_ids"], scale=scale,
                              feedback=feedback or None)
    if not (_same_mesh(_read(directory / FILES[1]), v) and
            _same_mesh(_read(directory / FILES[2]), b) and
            _consistent(load_json(directory / FILES[3]), r)):
        raise ValueError("layered mesh or prism quality disagrees with Tet4 companion")
