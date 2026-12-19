"""SPD physical mesh metrics in inverse squared recipe units, for MMG Medit files."""
import numpy as np

from .schema import keys, number


def _spd(m):
    if not np.isfinite(m).all() or not np.array_equal(m, np.swapaxes(m, -1, -2)):
        raise ValueError("metric must be finite and symmetric")
    values = np.linalg.eigvalsh(m)
    if np.any(values <= 0) or np.any(values[..., -1] / values[..., 0] > 1e6):
        raise ValueError("metric must be positive definite with condition number <= 1e6")
    return values


def field(points, config, scale, lines=None):
    mode = config["mode"]
    if mode == "anisotropic":
        raw = config.get("metric")
        if not isinstance(raw, list) or len(raw) != 3 or any(
                not isinstance(row, list) or len(row) != 3 for row in raw):
            raise ValueError("anisotropic metric requires a 3 by 3 matrix")
        m = np.array([[number(x, "metric coefficient", positive=False) for x in row] for row in raw])
        _spd(m)
        return np.broadcast_to(m, (len(points), 3, 3)).copy()
    if mode != "anisotropic-centerline" or lines is None:
        raise ValueError("anisotropic-centerline requires extracted centerlines")
    ratio = number(config.get("axial_ratio"), "axial_ratio")
    if not .1 <= ratio <= 10:
        raise ValueError("axial_ratio must be in [0.1,10]")
    from scipy.spatial import cKDTree

    p, q = lines.points[lines.edges.T]
    vectors = q - p
    norm = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("degenerate centerline edge")
    neighbors = config.get("metric_neighbors",1)
    if type(neighbors) is not int or not 1 <= neighbors <= 32:
        raise ValueError("metric_neighbors must be an integer in [1,32]")
    k = min(neighbors,len(vectors))
    tree = cKDTree((p+q)*.5)
    radius=config.get("metric_radius")
    if radius is not None:
        radius=number(radius,"metric_radius")*scale
        if neighbors!=1:
            raise ValueError("metric_radius and metric_neighbors>1 are mutually exclusive")
        if len(points)*len(vectors)>500000000:
            raise ValueError("smooth global metric work budget exceeded")
        # All segments contribute through normalized Gaussian weights.
        # Subtract minimum squared distance in the exponent for stability.
        # No nearest-k membership jump. Runtime is bounded by work budget.
        t=vectors/norm[:,None]
        h=lines.target[lines.edges].mean(axis=1)/scale
        edge_metric=(np.eye(3)[None,:,:]+(ratio**-2-1)*t[:,:,None]*t[:,None,:])/h[:,None,None]**2
        centers=(p+q)*.5
        m=np.empty((len(points),3,3))
        block=max(1,min(8192,1000000//len(vectors)))
        for start in range(0,len(points),block):
            end=min(start+block,len(points))
            delta=(points[start:end,None,:]-centers[None,:,:])/radius
            d2=np.einsum("nki,nki->nk",delta,delta)
            exponent=-.5*(d2-d2.min(axis=1)[:,None])
            w=np.exp(exponent)
            w/=w.sum(axis=1)[:,None]
            m[start:end]=np.einsum("nk,kij->nij",w,edge_metric)
    elif k == 1:
        ids = tree.query(points)[1]
        t = vectors[ids] / norm[ids,None]
        h = lines.target[lines.edges[ids]].mean(axis=1) / scale
        m = (np.eye(3)[None,:,:] + (ratio**-2-1)*t[:,:,None]*t[:,None,:])
        m /= h[:,None,None]**2
    else:
        # Average full SPD tensors, not signed tangent vectors: antiparallel
        # segments produce identical tensors and branch vectors cannot cancel.
        # Query in bounded blocks to avoid a full N*K*3*3 array.
        edge_t = vectors/norm[:,None]
        h = lines.target[lines.edges].mean(axis=1)/scale
        edge_metric = (np.eye(3)[None,:,:] +
                       (ratio**-2-1)*edge_t[:,:,None]*edge_t[:,None,:])
        edge_metric /= h[:,None,None]**2
        m = np.empty((len(points),3,3))
        for start in range(0,len(points),32768):
            end = min(start+32768,len(points))
            d,ids = tree.query(points[start:end],k=k)
            # A local distance floor prevents singular weighting at midpoints.
            # Keep all equidistant branches, and favor nearer segments.
            bandwidth = np.maximum(d[:,-1:],np.finfo(float).tiny)
            weights = 1/(1+(d/bandwidth)**2*16)**2
            weights /= weights.sum(axis=1)[:,None]
            m[start:end] = np.einsum("nk,nkij->nij",weights,edge_metric[ids])
    # Symmetrize exactly to avoid round-off-induced asymmetry.
    m = (m + m.transpose(0, 2, 1)) * .5
    _spd(m)
    return m


def file_values(m):
    """Medit symmetric tensor file order (not the MMG C API order)."""
    _spd(m)
    return m[:, (0, 1, 1, 2, 2, 2), (0, 0, 1, 0, 1, 2)]


def stats(m):
    eigen = _spd(m)
    return {"eigenvalue_range_recipe_units_minus2": [float(eigen.min()), float(eigen.max())],
            "principal_size_range_recipe_units": [float(1 / np.sqrt(eigen.max())),
                                                   float(1 / np.sqrt(eigen.min()))]}


def write_snapshot(path, points, config, scale, lines):
    import meshio

    m = field(points, config, scale, lines)
    meshio.write_points_cells(path, points, [("vertex", np.arange(len(points))[:, None])],
                              point_data={"Metric_recipe_units_minus2": m.reshape(-1, 9)})


def verify_snapshot(path, config, scale, lines, recorded, expected_points=None):
    from .bundle_io import _read, _consistent

    mesh = _read(path)
    if ([b.type for b in mesh.cells] != ["vertex"] or
            not np.array_equal(mesh.cells[0].data.ravel(), np.arange(len(mesh.points))) or
            (expected_points is not None and not np.array_equal(mesh.points, expected_points))):
        raise ValueError("invalid anisotropic metric snapshot points")
    m = field(mesh.points, config, scale, lines)
    if (not np.allclose(mesh.point_data["Metric_recipe_units_minus2"], m.reshape(-1, 9),
                       rtol=1e-12, atol=0) or not _consistent(recorded, stats(m))):
        raise ValueError("anisotropic metric snapshot disagrees with requested field")
