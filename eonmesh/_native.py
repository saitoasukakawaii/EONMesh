"""Optional native entry points. Keep these independent of recipes and bundle I/O."""

import numpy as np


def core():
    try:
        import _eonmesh
    except ImportError as exc:
        raise ImportError("build the EONMesh extension with pip install ./native") from exc
    return _eonmesh


def kernel(name):
    """Resolve only requested entry points, including on older installations."""
    try:
        import _eonmesh_spr

        return getattr(_eonmesh_spr, name)
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            f"native optimization needs _eonmesh_spr.{name}. Rebuild ./native or use "
            "the EONMESH_TET_ONLY and EONMESH_PYTHON CMake options."
        ) from exc


def preflight(cfg):
    if "native_delaunay" in cfg.get("geometry", {}):
        try:
            kernel("delaunay")
        except ImportError as exc:
            raise ImportError("build the native extension with EONMESH_TETGEN_SOURCE") from exc
    for stage, entry in (("spr", "optimize"), ("layer_opt", "columns")):
        if cfg.get(stage, {}).get("backend") == "native":
            kernel(entry)
    if "interface" in cfg.get("layer_opt", {}):
        kernel("refine_interface")


def _tensors(points, field):
    m = np.asarray(field)
    if m.shape != (len(points), 3, 3) or m.dtype.kind not in "iuf":
        raise ValueError("expected one 3x3 optimization tensor per node")
    # Dyadic products in the wall field can differ by one rounding bit
    # across the diagonal. Accept round-off only, then require exact SPD in C++.
    mt = m.swapaxes(1, 2)
    if not np.allclose(m, mt, rtol=1e-13, atol=0):
        raise ValueError("asymmetric optimization metric")
    return (0.5 * m + 0.5 * mt).reshape(-1, 9)


def optimize(points, cells, regions, skip, fixed, field, p):
    """One ownership transfer for all growth and smoothing sweeps."""
    return kernel("optimize")(
        points,
        cells,
        regions,
        _tensors(points, field),
        skip.astype(np.int8),
        fixed.astype(np.int8),
        p["max_seeds"],
        p["max_vertices"],
        p["max_states"],
        p["target"],
        p["passes"],
        p["reconnect"],
        p["smooth"],
    )


def columns(points, cells, regions, layer, field, layout, work, p):
    return kernel("columns")(
        points,
        cells,
        regions,
        _tensors(points, field),
        layer,
        layout.roots,
        layout.station,
        work,
        p["passes"],
        p["max_tilt_deg"],
        p["target"],
        p["reconnect"],
        *([p["sliver_passes"]] if p.get("sliver_passes") else []),
    )
