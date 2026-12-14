"""Tangent acceptance at audited accepted states, without a new solve."""
import numpy as np

from eonmesh.stabilized_continuity import pressure_rows
from eonmesh.stabilized_jacobian import pressure_action, frozen_geometry_blocks


def peak(a):
    return float(np.max(np.abs(a)))


def check_tangent(args, controls, *, dt, previous_dt, order, seed, endpoint_rate):
    """Check independent partials and the coupled BE/BDF2 endpoint action."""
    x, t, u, p, ud, w = args
    if dt <= 0 or previous_dt < 0 or order != (1 if previous_dt == 0 else 2):
        raise ValueError("invalid accepted tangent history clock")
    alpha = 1/dt + (0 if order == 1 else 1/(dt+previous_dt))
    edges = x[t[:, 1:]] - x[t[:, :1]]
    length = float(np.linalg.svd(edges, compute_uv=False).min())
    if not np.isfinite(length) or length <= 0:
        raise ValueError("invalid tangent perturbation scale")
    rng = np.random.default_rng(seed)
    def direction(a, scale):
        return rng.uniform(-1, 1, a.shape)*scale

    names = ("current", "velocity", "pressure", "velocity_rate", "mesh_velocity")
    indices = (0, 2, 3, 4, 5)
    directions = dict(zip(names, (
        direction(x, length*.1), direction(u, max(peak(u), 1e-6)),
        direction(p, max(peak(p), 1e-6)), direction(ud, max(peak(ud), 1e-6)),
        direction(w, max(peak(w), length*alpha*.1)))))
    baseline = pressure_rows(*args, **controls)
    base_scale = max(peak(baseline[k]) for k in
                     ("galerkin", "pspg_inertia", "pspg_advection", "pspg_pressure"))
    eps = np.finfo(float).eps
    reports = {}
    blocks = frozen_geometry_blocks(*args, **controls)

    def verify(name, delta):
        actual = pressure_action(*args, **controls, **{"d_"+k:v for k,v in delta.items()})
        records = []
        for h in (1e-4, 5e-5):
            plus, minus = list(args), list(args)
            for k, i in zip(names, indices):
                if k in delta:
                    plus[i] = args[i]+h*delta[k]
                    minus[i] = args[i]-h*delta[k]
            if name == "endpoint":
                # Recompute the perturbed rates through the accepted-history
                # map, independently of the analytic alpha chain above.
                plus[4], plus[5] = endpoint_rate(h*delta["velocity"], h*delta["current"])
                minus[4], minus[5] = endpoint_rate(-h*delta["velocity"], -h*delta["current"])
            fd = (pressure_rows(*plus, **controls)["residual"]-
                  pressure_rows(*minus, **controls)["residual"])/(2*h)
            scale = max(peak(actual), peak(fd))
            error = peak(actual-fd)
            bound = 2e-6*scale + 128*eps*base_scale/h
            if not np.isfinite(error) or error > bound:
                raise ValueError("archived tangent finite difference failed: " + name)
            records.append(dict(h=h, max_abs_error=error, error_bound=bound,
                                relative_error=error/max(scale, np.finfo(float).tiny)))
        reports[name] = dict(max_abs_action=peak(actual), finite_difference=records)
        if name in blocks:
            sparse = blocks[name]@delta[name].ravel()
            error = peak(sparse-actual)
            # Account for cancellation using an independent absolute row sum.
            bound = 1e-12*peak(abs(blocks[name])@np.abs(delta[name]).ravel())
            if not np.isfinite(error) or error > bound:
                raise ValueError("archived sparse block differs: " + name)
            reports[name].update(sparse_max_abs_error=error, sparse_error_bound=bound)
        return actual

    for k in names:
        verify(k, {k:directions[k]})
    verify("endpoint", dict(current=directions["current"], velocity=directions["velocity"],
                            pressure=directions["pressure"],
                            velocity_rate=alpha*directions["velocity"],
                            mesh_velocity=alpha*directions["current"]))
    P = blocks["pressure"]
    gauge = peak(P@np.ones(len(x)))
    gauge_bound = 1e-12*peak(np.asarray(abs(P).sum(axis=1)))
    if gauge > gauge_bound:
        raise ValueError("archived pressure gauge failed")
    return dict(order=order, endpoint_rate_coefficient=alpha,
                direction_seed=seed, pressure_gauge_error=gauge,
                pressure_gauge_bound=gauge_bound, directions=reports)
