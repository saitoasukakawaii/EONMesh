"""Optional native entry points. Keep these independent of recipes and bundle I/O."""

import numpy as np


def core():
    try:
        import _eonmesh
    except ImportError as exc:
        raise ImportError("build the EONMesh extension with pip install ./native") from exc
    return _eonmesh


def spr_kernel():
    try:
        from _eonmesh_spr import reconnect
    except ImportError as exc:
        raise ImportError(
            "spr.backend=native requires _eonmesh_spr. Build ./native or use the "
            "EONMESH_TET_ONLY and EONMESH_PYTHON CMake options."
        ) from exc
    return reconnect


def reconnect(points, cells, regions, skip, field, p, stats):
    """Cross the Python/C++ boundary once per growth sweep."""
    kernel = spr_kernel()
    m = np.asarray(field)
    if m.shape != (len(points), 3, 3) or m.dtype.kind not in "iuf":
        raise ValueError("expected one 3x3 SPR tensor per node")
    # Dyadic products in the wall field can differ by one rounding bit
    # across the diagonal. Accept round-off only, then require exact SPD in C++.
    mt = m.swapaxes(1, 2)
    if not np.allclose(m, mt, rtol=1e-13, atol=0):
        raise ValueError("asymmetric SPR metric")
    symmetric = (0.5 * m + 0.5 * mt).reshape(-1, 9)
    updated, counts = kernel(
        points,
        cells,
        regions,
        symmetric,
        skip.astype(np.int8),
        p["max_seeds"],
        p["max_vertices"],
        p["max_states"],
        p["target"],
    )
    cells[:] = updated
    stats.update(counts)
