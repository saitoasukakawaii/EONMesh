"""Source-graph metric gradation evidence for the actual MMG input."""
import numpy as np

from .schema import keys, number
from .metric import _spd, field, stats

FIELD = "Metric_recipe_units_minus2"
RAW_FIELD = "RawMetric_recipe_units_minus2"
_EDGE_ORDER = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


def settings(config):
    """Validate an opt-in policy before any mesher or smoothing is called."""
    if "metric_gradation" not in config:
        return None
    if (config.get("mode") not in ("anisotropic", "anisotropic-centerline")
            or config.get("domain", "all") != "all"
            or config.get("preserve_surface", True) is not True
            or "quality_guard" not in config):
        raise ValueError("metric_gradation requires all-domain anisotropic MMG, fixed surface and quality_guard")
    p = config["metric_gradation"]
    keys(p, (), ("factor", "max_log_change", "max_passes", "anchors"))
    factor = number(p.get("factor", 1.3), "metric gradation factor")
    cap = number(p.get("max_log_change", 2.), "maximum metric log change")
    passes = p.get("max_passes", 200)
    anchors = p.get("anchors", "none")
    if (not 1 < factor <= 10 or type(passes) is not int or not 1 <= passes <= 1000
            or anchors not in ("none", "boundary")):
        raise ValueError("invalid metric_gradation controls")
    return dict(factor=factor, max_log_change=cap, max_passes=passes, anchors=anchors)


def _graph(state, policy):
    p, c, _, a, _ = state
    # Bound extraction before allocating the six edges per element. The
    # standalone smoother also limits distinct edges and points to 200k.
    if len(p) > 200000 or len(c) > 200000:
        raise ValueError("reference metric gradation source mesh size exceeded")
    edges = np.unique(np.sort(c[:, _EDGE_ORDER].reshape(-1, 2), axis=1), axis=0)
    if len(edges) > 200000:
        raise ValueError("reference metric gradation source graph size exceeded")
    fixed = np.unique(a.faces) if policy["anchors"] == "boundary" else np.empty(0, dtype=int)
    return edges, fixed


def _logm(m):
    # This audit operates on the actual supplied tensors, independently
    # of the iteration state or the smoother's convergence receipt.
    values, vectors = np.linalg.eigh(m)
    return np.einsum("nik,nk,njk->nij", vectors, np.log(values), vectors)


def _audit(raw, actual, edges, fixed, policy):
    raw, actual = np.asarray(raw), np.asarray(actual)
    if (raw.ndim != 3 or raw.shape[1:] != (3, 3) or actual.shape != raw.shape
            or raw.dtype.kind not in "iuf" or actual.dtype.kind not in "iuf"):
        raise ValueError("invalid MMG metric input tensor layout")
    _spd(raw)
    _spd(actual)
    if not np.array_equal(actual[fixed], raw[fixed]):
        raise ValueError("MMG metric input changed anchored tensors")
    first, last = _logm(raw), _logm(actual)
    u, v = edges.T

    def peak_jump(x):
        return float(np.max(np.linalg.norm((x[u]-x[v]).reshape(-1, 9), axis=1)))

    limit = float(2*np.log(policy["factor"]))
    tol = 1e-10*max(1., limit)
    change = float(np.max(np.linalg.norm((last-first).reshape(-1, 9), axis=1)))
    initial_jump, final_jump = peak_jump(first), peak_jump(last)
    if (not np.isfinite([initial_jump, final_jump, change]).all()
            or final_jump > limit+tol or change > policy["max_log_change"]+tol):
        raise ValueError("MMG metric input failed source-graph gradation audit")
    return dict(format=1, settings=policy, graph_edges=int(len(edges)),
                anchored_nodes=int(len(fixed)), raw_metric=stats(raw),
                supplied_metric=stats(actual), initial_max_jump=initial_jump,
                final_max_jump=final_jump, max_log_change=change,
                jump_limit=limit, absolute_tolerance=tol,
                anchors_preserved=True, source_graph_verified=True,
                metric="log-Euclidean Frobenius", output_mesh_gradation_verified=False)


def prepare(state, config, scale, lines):
    """Generate the tensor array to be written to MMG, with a separate audit."""
    from .metric_gradation import smooth

    policy = settings(config)
    if policy is None:
        raise ValueError("metric_gradation policy missing")
    edges, fixed = _graph(state, policy)
    raw = field(state[0], config, scale, lines)
    actual, _ = smooth(raw, edges, fixed_nodes=fixed,
                       factor=policy["factor"], max_log_change=policy["max_log_change"],
                       max_passes=policy["max_passes"])
    return raw, actual, _audit(raw, actual, edges, fixed, policy)


def write_snapshot(path, points, raw, actual):
    """Store the exact nodal arrays used by the caller, not a second search."""
    import meshio

    meshio.write_points_cells(path, points, [("vertex", np.arange(len(points))[:, None])],
                             point_data={FIELD: actual.reshape(-1, 9),
                                         RAW_FIELD: raw.reshape(-1, 9)})


def verify_snapshot(path, state, config, scale, lines, recorded):
    """Check the actual retained input on the guarded original source graph.

    Reconstruct the recipe's raw field but never rerun smooth() or MMG.
    This certifies admissibility, not a unique regularization optimum.
    """
    from .bundle_io import _consistent, _read

    policy = settings(config)
    if policy is None:
        raise ValueError("metric_gradation policy missing")
    edges, fixed = _graph(state, policy)
    mesh = _read(path)
    points = state[0]
    if ([b.type for b in mesh.cells] != ["vertex"]
            or not np.array_equal(mesh.cells[0].data, np.arange(len(points))[:, None])
            or not np.array_equal(mesh.points, points)
            or set(mesh.point_data) != {FIELD, RAW_FIELD}):
        raise ValueError("invalid graded metric snapshot identities")
    raw = field(points, config, scale, lines)
    prior, actual = mesh.point_data[RAW_FIELD], mesh.point_data[FIELD]
    if (prior.shape != (len(points), 9) or actual.shape != prior.shape
            or not np.allclose(prior, raw.reshape(-1, 9), rtol=1e-12, atol=0)):
        raise ValueError("graded metric snapshot raw field differs from recipe")
    actual = actual.reshape(-1, 3, 3)
    # Verify anchors against the reconstructed field, not a forged prior.
    report = _audit(raw, actual, edges, fixed, policy)
    if not _consistent(recorded.get("metric_gradation"), report) or not _consistent(
            recorded.get("metric"), stats(actual)):
        raise ValueError("graded metric snapshot receipt differs from independent audit")
    return report
