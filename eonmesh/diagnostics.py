"""Localize poor tetrahedra and independently audit achieved anisotropic metrics."""
from pathlib import Path

import numpy as np

from .bundle import _read, check
from .config import SCALES, load_json
from .quality import _OUTWARD, analyze

EDGES = np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])


def _stats(x):
    q = np.percentile(x, [5, 50, 95])
    return {"min": float(x.min()), "p05": float(q[0]), "median": float(q[1]),
            "p95": float(q[2]), "mean": float(x.mean()), "max": float(x.max())}


def dihedral_angles(points, cells):
    """Interior dihedral angles in degrees, six per tetrahedron."""
    xyz = points[cells[:, _OUTWARD]]
    normals = np.cross(xyz[:,:,1] - xyz[:,:,0], xyz[:,:,2] - xyz[:,:,0])
    norm = np.linalg.norm(normals, axis=2)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("invalid tetrahedral face normal")
    normals /= norm[:,:,None]
    dot = np.einsum("ijk,ijk->ij", normals[:,EDGES[:,0]], normals[:,EDGES[:,1]])
    return np.degrees(np.arccos(np.clip(-dot, -1, 1)))


def hotspots(points, cells, regions, tags, *, limit=20, threshold=.15, anatomy=None):
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("limit must be an integer in [1,1000]")
    if type(threshold) not in (float, int) or not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0,1]")
    points, cells, regions, tags = map(np.asarray, (points,cells,regions,tags))
    a = analyze(points,cells,regions)
    if tags.shape != (len(a.faces),):
        raise ValueError("physical tag shape mismatch")
    from .repair import _locked

    fixed = np.zeros(len(points), dtype=bool)
    fixed[_locked(points,cells,regions,anatomy)] = True
    exterior = np.zeros(len(points),dtype=bool)
    interface = np.zeros(len(points),dtype=bool)
    exterior[a.faces[a.neighbors < 0]] = True
    interface[a.faces[a.neighbors >= 0]] = True
    out = {"format":1,"threshold":threshold,"limit_per_region":limit,"regions":{}}
    # This is a vertex-contact classification, not a face adjacency claim.
    for region in np.unique(regions):
        ids = np.flatnonzero(regions == region)
        bad = ids[a.mean_ratio[ids] < threshold]
        locked = fixed[cells[bad]].sum(axis=1)
        chosen = ids[np.lexsort((ids,a.mean_ratio[ids]))[:limit]]
        angles = dihedral_angles(points,cells[chosen])
        # One surface scan for the selected set rather than O(limit * faces).
        selected_nodes = np.unique(cells[chosen])
        relevant = np.isin(a.faces, selected_nodes).any(axis=1)
        node_tags = {int(n): set() for n in selected_nodes}
        for face, tag in zip(a.faces[relevant], tags[relevant]):
            for node in face:
                if int(node) in node_tags:
                    node_tags[int(node)].add(int(tag))
        rows = []
        for i, cell in enumerate(chosen):
            nodes = cells[cell]
            incident_tags = set().union(*(node_tags[int(n)] for n in nodes))
            rows.append({"cell_id":int(cell+1),"mean_ratio":float(a.mean_ratio[cell]),
                         "volume_m3":float(a.volumes[cell]),"min_dihedral_deg":float(angles[i].min()),
                         "max_dihedral_deg":float(angles[i].max()),
                         "centroid_m":points[nodes].mean(axis=0).tolist(),
                         "node_ids":(nodes+1).tolist(),"locked_nodes":int(fixed[nodes].sum()),
                         "touches_exterior":bool(exterior[nodes].any()),
                         "touches_interface":bool(interface[nodes].any()),
                         "incident_vertex_patch_tags":sorted(incident_tags)})
        out["regions"][str(region)] = {
            "tetrahedra":len(ids),"below_threshold":len(bad),
            "below_threshold_all_vertices_locked":int(np.count_nonzero(locked==4)),
            "below_threshold_with_movable_vertex":int(np.count_nonzero(locked<4)),
            "worst_cells":rows}
    return out


def metric_quality(points,cells,regions,config,scale,lines=None):
    """Centroid-frozen target tensor; repeated element-edge samples, not unique edges."""
    from .metric import field

    a = analyze(points,cells,regions)
    q = np.empty(len(cells))
    lengths = np.empty((len(cells),6))
    for start in range(0,len(cells),65536):
        end = min(start+65536,len(cells))
        xyz = points[cells[start:end]]/scale
        m = field(xyz.mean(axis=1)*scale,config,scale,lines)
        d = xyz[:,EDGES[:,1]] - xyz[:,EDGES[:,0]]
        squared = np.einsum("nki,nij,nkj->nk",d,m,d)
        if not np.isfinite(squared).all() or np.any(squared<=0):
            raise ValueError("invalid metric edge length")
        sign, logdet = np.linalg.slogdet(m)
        if np.any(sign<=0):
            raise ValueError("non-positive metric determinant")
        # q_M = 12*(3*V*sqrt(det(M)))^(2/3)/sum(e^T M e), V in recipe units.
        volume = a.volumes[start:end]/scale**3
        q[start:end] = 12*np.exp((2*np.log(3*volume)+logdet)/3)/squared.sum(axis=1)
        lengths[start:end] = np.sqrt(squared)
    if not np.isfinite(q).all() or np.any(q<=0) or np.any(q>1+1e-9):
        raise ValueError("invalid metric mean ratio")
    q = np.minimum(q,1.)
    result = {}
    for region in np.unique(regions):
        mask = regions==region
        edge = lengths[mask].ravel()
        result[str(region)] = {"tetrahedra":int(mask.sum()),"euclidean_mean_ratio":_stats(a.mean_ratio[mask]),
                               "metric_mean_ratio":_stats(q[mask]),"metric_edge_length":_stats(edge),
                               "edge_samples_in_0p7_to_1p4":float(np.mean((edge>=.7)&(edge<=1.4)))}
    return result


def hotspot_bundle(directory, *, limit=20, threshold=.15):
    directory=Path(directory)
    check(directory)
    if (directory/"hybrid.json").exists():
        directory=directory/"tet4"
    v=_read(directory/"volume.vtu")
    b=_read(directory/"boundaries.vtu")
    return hotspots(v.points,v.cells_dict["tetra"],v.get_cell_data("RegionID","tetra"),
                    b.cell_data["BoundaryID"][0],limit=limit,threshold=threshold,
                    anatomy=v.cell_data["AnatomyID"][0] if "AnatomyID" in v.cell_data else None)


def metric_bundle(directory):
    directory=Path(directory)
    check(directory)
    cfg=load_json(directory/"recipe.json")
    config=cfg.get("adapt",{})
    if config.get("mode") not in ("anisotropic","anisotropic-centerline"):
        raise ValueError("metric-check requires an anisotropic MMG recipe")
    lines=None
    if config["mode"]=="anisotropic-centerline":
        from .centerline import read

        lines=read(directory/"centerline.vtu")
    scale=SCALES[cfg["units"]]
    result={"format":1,"sampling":"centroid-frozen; six edge samples per Tet4",
            "decision":load_json(directory/"adaptation.json").get("quality_guard",{}).get("decision","not_guarded"),
            "stages":{}}
    from .adapt_guard import FILES, read_snapshot

    for name,file in zip(("before","candidate"),FILES):
        if (directory/file).exists():
            points,cells,regions,_,_=read_snapshot(directory/file)
            result["stages"][name]=metric_quality(points,cells,regions,config,scale,lines)
    mesh=_read(directory/"volume.vtu")
    result["stages"]["selected"]=metric_quality(mesh.points,mesh.cells_dict["tetra"],
                            mesh.get_cell_data("RegionID","tetra"),config,scale,lines)
    return result
