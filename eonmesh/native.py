"""Explicit, optional C++20 kernels. Pure Python installation stays independent."""
import numpy as np


def core():
    try:
        import _eonmesh
    except ImportError as exc:
        raise ImportError("build the EONMesh extension with pip install ./native") from exc
    return _eonmesh


def topology(points, cells, regions):
    """Return vertex offsets, incident cell IDs and opposite-face neighbors (-1 outside)."""
    p, t, r = map(np.asarray, (points, cells, regions))
    return core().analyze(p, t, r, True, 0.)[5:]
