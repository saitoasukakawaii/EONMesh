"""Pressure-only candidate at the target endpoint with three real BDF2 layers.

This function changes only the endpoint fluid pressure. It never publishes a
native restart, imposes a pressure boundary condition, or corrects momentum.
The caller is responsible for authenticating the history and geometry.
"""
import numpy as np

from .bdf2_history import endpoint_rate
from .stabilized_pressure_projection import project_pressure


def project_endpoint(points, cells, regions, target, older, dt, previous_dt,
                     *, density, tau, convection=True):
    """Return a separate candidate, endpoint rates and pressure diagnostics."""
    x, t, r = map(np.asarray, (points, cells, regions))
    if (x.ndim != 2 or x.shape[1:] != (3,) or not len(x) or x.dtype.kind not in 'iuf'
            or not np.isfinite(x).all() or t.ndim != 2 or t.shape[1:] != (4,)
            or not len(t) or t.dtype.kind not in 'iu' or np.any(t < 0) or np.any(t >= len(x))
            or r.shape != (len(t),) or r.dtype.kind not in 'iu'
            or not np.all(np.isin(r, (10, 20))) or not np.any(r == 10)):
        raise ValueError('invalid target Tet4 geometry')
    schema = dict(physical=10, previous_physical=10, solid_displacement=3,
                  previous_displacement=3)
    for state, widths in ((target, schema), (older, dict(physical=10, solid_displacement=3))):
        if set(state) != set(widths):
            raise ValueError('invalid target BDF2 history schema')
        for key, width in widths.items():
            a = np.asarray(state[key])
            if a.shape != (len(x), width) or a.dtype.kind != 'f' or not np.isfinite(a).all():
                raise ValueError('invalid target history field '+key)
    rate = endpoint_rate(target, older, dt, previous_dt)
    fluid = t[r == 10]
    ids = np.unique(fluid)
    local = np.searchsorted(ids, fluid)
    phys = target['physical'][ids]
    p, report = project_pressure(x[ids]+phys[:, 4:7], local, phys[:, :3], phys[:, 3],
                                 rate[ids, :3], rate[ids, 4:7], density=density,
                                 tau=tau, convection=convection)
    out = {k:np.asarray(v).copy() for k, v in target.items()}
    out['physical'][ids, 3] = p
    # Re-read the stored correction; low-precision state arrays must not
    # silently round an accepted binary64 pressure into a different result.
    if not np.array_equal(out['physical'][ids, 3], p):
        raise ValueError('target state cannot represent corrected pressure exactly')
    return out, rate, dict(report, fluid_node_ids=ids.tolist(),
                           native_restart_compatible=False, pressure_only=True)
