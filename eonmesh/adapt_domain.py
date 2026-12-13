"""Fluid-only MMG on a conforming FSI complex, with immutable solid mesh."""
import numpy as np

from .config import number
from .domains import interface_pairs, label_faces, split
from .quality import analyze


def _canonical_domain(d):
    order = np.lexsort(d.points.T[::-1])
    remap = np.empty(len(order), dtype=np.int64)
    remap[order] = np.arange(len(order))
    cells = np.sort(remap[d.cells], axis=1)
    cells = cells[np.lexsort(cells.T[::-1])]
    faces = np.column_stack((np.sort(remap[d.faces], axis=1), d.tags))
    faces = faces[np.lexsort(faces.T[::-1])]
    return d.points[order], cells, faces


def verify_solid(before, after):
    """Coordinate-canonical exact solid comparison, independent of global IDs."""
    old = split(before[0], before[1], before[2], before[3], before[4])
    new = split(after[0], after[1], after[2], after[3], after[4])
    if len(old) != 2 or len(new) != 2:
        raise ValueError("fluid-only adaptation requires a conforming FSI mesh")
    if not all(np.array_equal(x, y) for x,y in
               zip(_canonical_domain(old[1]), _canonical_domain(new[1]))):
        raise ValueError("fluid-only adaptation changed the solid mesh")


def remesh_fluid(points, cells, regions, analysis, tags, config, scale, lines):
    from scipy.spatial import cKDTree
    from .adapt import remesh, _check_surfaces
    from .collision import check_intersections

    if config.get("preserve_surface", True) is not True or "quality_guard" not in config:
        raise ValueError("fluid-only adaptation requires preserve_surface=true and quality_guard")
    domains = split(points, cells, regions, analysis, tags)
    if len(domains) != 2:
        raise ValueError("fluid-only adaptation requires a conforming FSI mesh")
    fluid, solid = domains
    local_regions = np.full(len(fluid.cells), 10, dtype=np.int64)
    local = analyze(fluid.points, fluid.cells, local_regions)
    lookup = {tuple(sorted(row)): int(tag) for row,tag in zip(fluid.faces,fluid.tags)}
    local_tags = label_faces(local, lookup)
    options = {k:v for k,v in config.items() if k!="domain"}
    p, t, region, a, ftag, receipt = remesh(
        fluid.points, fluid.cells, local_regions, local, local_tags, options, scale, lines)
    # MMG may renumber surface vertices or round coordinates in file I/O.
    # Match the complete original surface once and snap exactly to it. Verify
    # again afterwards; no tolerance-based merging of unconstrained vertices.
    old_ids = np.unique(fluid.faces)
    new_ids = np.unique(a.faces)
    tolerance = max(float(np.max(np.abs(points))), scale) * 1e-12
    distances, indices = cKDTree(fluid.points[old_ids]).query(p[new_ids])
    if len(new_ids)!=len(old_ids) or np.any(distances>tolerance) or len(np.unique(indices))!=len(old_ids):
        raise ValueError("fluid-only adaptation changed locked surface identities")
    p = p.copy()
    p[new_ids] = fluid.points[old_ids[indices]]
    a = analyze(p,t,region)
    # a.faces order depends only on unchanged connectivity.
    _check_surfaces((fluid.points,fluid.faces,fluid.tags),(p,a.faces,ftag),tolerance)
    fs = split(p,t,region,a,ftag)[0]
    pairs = interface_pairs(fs, solid) - 1
    shared = np.zeros(len(p),dtype=bool)
    shared[pairs[:,0]] = True
    remap = np.empty(len(p),dtype=np.int64)
    remap[pairs[:,0]] = pairs[:,1]
    remap[~shared] = len(solid.points) + np.arange(np.count_nonzero(~shared))
    xyz = np.vstack((solid.points,p[~shared]))
    # Original solid coordinates and local connectivity are retained exactly.
    tet = np.vstack((remap[t],solid.cells))
    reg = np.r_[region,np.full(len(solid.cells),20,dtype=np.int64)]
    exterior = {}
    for faces, labels, mapping, interface in (
        (a.faces,ftag,remap,3),(solid.faces,solid.tags,np.arange(len(solid.points)),13)
    ):
        for face,tag in zip(faces,labels):
            if tag!=interface:
                key=tuple(sorted(mapping[face]))
                if key in exterior:
                    raise ValueError("fluid-only adaptation produced duplicate exterior faces")
                exterior[key]=int(tag)
    result = analyze(xyz,tet,reg)
    newtags = label_faces(result,exterior)
    new = (xyz,tet,reg,result,newtags)
    old = (points,cells,regions,analysis,tags)
    verify_solid(old,new)
    interface_pairs(*split(xyz,tet,reg,result,newtags))
    _check_surfaces((points,analysis.faces,tags),(xyz,result.faces,newtags),tolerance)
    check_intersections(xyz,result.faces,context="fluid-only MMG3D output")
    limit=number(config.get("max_volume_change",.01),"max_volume_change",positive=False)
    changes = {key: result.report["regions"][key]["volume"]["sum"] /
               prior["volume"]["sum"] - 1 for key,prior in analysis.report["regions"].items()}
    if any(abs(v)>limit+1e-12 for v in changes.values()):
        raise ValueError("fluid-only adaptation exceeds regional volume limit")
    receipt.update(domain="fluid",before=analysis.report,after=result.report,relative_volume_change=changes)
    if config["mode"] in ("anisotropic","anisotropic-centerline"):
        from .metric import field,stats

        # The bundle snapshot records the target over the whole input mesh.
        # This is diagnostic only: MMG received just the fluid restriction.
        receipt["metric"] = stats(field(points,config,scale,lines))
    return (*new,receipt)
