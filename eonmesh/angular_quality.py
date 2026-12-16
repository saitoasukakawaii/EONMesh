"""Angular quality reports by physical region and anatomical subdivision."""
import numpy as np

from .config import number
from .tet_angles import dihedral_angles


def report(points, cells, regions, anatomy=None, *, threshold_deg=15., limit=10):
    """Read-only Tet4 report, with original zero-based cell IDs.

    The angle margin is the distance from either zero or 180 degrees.
    Threshold counts are a mesh-quality diagnostic, not a clinical or
    solver convergence criterion. No cells or physical fields change.
    """
    t, r = np.asarray(cells), np.asarray(regions)
    if (t.ndim != 2 or t.shape[1] != 4 or not len(t)
            or r.shape != (len(t),) or r.dtype.kind not in "iu" or np.any(r <= 0)):
        raise ValueError("invalid angular report region labels")
    threshold = number(threshold_deg, "angular quality threshold")
    if threshold > 70 or type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("invalid angular report controls")
    if anatomy is not None:
        a = np.asarray(anatomy)
        if a.shape != r.shape or a.dtype.kind not in "iu" or np.any(a <= 0):
            raise ValueError("invalid angular report anatomy labels")
    angles = dihedral_angles(points, t)
    low, high = angles.min(axis=1), angles.max(axis=1)
    margin = np.minimum(low, 180.-high)
    def summarize(ids):
        m = margin[ids]
        count = int(np.count_nonzero(m < threshold))
        worst = ids[np.lexsort((ids, m))[:limit]]
        return dict(tetrahedra=len(ids), min_dihedral_deg=float(low[ids].min()),
                    max_dihedral_deg=float(high[ids].max()),
                    min_margin_deg=float(m.min()),
                    p05_margin_deg=float(np.percentile(m, 5)),
                    median_margin_deg=float(np.median(m)),
                    below_threshold=count, fraction_below=count/len(ids),
                    worst_cells=[dict(cell_id=int(i), margin_deg=float(margin[i]),
                                      min_dihedral_deg=float(low[i]),
                                      max_dihedral_deg=float(high[i]))
                                 for i in worst])
    out = dict(format=1, cell_id_base=0, threshold_deg=threshold, limit=limit,
               total=summarize(np.arange(len(t))),
               regions={str(k): summarize(np.flatnonzero(r == k)) for k in np.unique(r)},
               anatomy={}, region_anatomy={},
               scope="Tet4 geometric angle margin only")
    if anatomy is not None:
        out["anatomy"] = {str(k): summarize(np.flatnonzero(a == k)) for k in np.unique(a)}
        out["region_anatomy"] = {
            str(k): {str(j): summarize(np.flatnonzero((r == k)&(a == j)))
                     for j in np.unique(a[r == k])}
            for k in np.unique(r)}
    return out


def mesh_report(mesh, *, threshold_deg=15., limit=10):
    """Read existing pure Tet4 mesh data, without mutating the mesh object."""
    if any(block.type != "tetra" for block in mesh.cells):
        raise ValueError("angular report requires a pure Tet4 mesh")
    t = mesh.cells_dict["tetra"]
    r = mesh.get_cell_data("RegionID", "tetra")
    a = mesh.get_cell_data("AnatomyID", "tetra") if "AnatomyID" in mesh.cell_data else None
    return report(mesh.points, t, r, a, threshold_deg=threshold_deg, limit=limit)


def bundle_report(directory, *, threshold_deg=15., limit=10):
    from pathlib import Path

    from .bundle import _read, check

    path = Path(directory)
    check(path)
    companion = (path/"hybrid.json").is_file()
    mesh_path = path/"tet4"/"volume.vtu" if companion else path/"volume.vtu"
    out = mesh_report(_read(mesh_path), threshold_deg=threshold_deg, limit=limit)
    out["tet4_companion"] = companion
    return out
