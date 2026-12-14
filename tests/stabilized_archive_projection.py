"""Source-only pressure recovery from fixed accepted geometry and rates."""
import numpy as np

from eonmesh.stabilized_continuity import pressure_rows
from eonmesh.stabilized_pressure_projection import project_pressure, PressureCompatibilityError


def peak(a):
    return float(np.max(np.abs(a)))


def check_projection(args, controls, *, seed):
    x, t, u, p, ud, w = args
    # Dense independent P1 gradient Gram and lumped volume gauge.
    A = np.zeros((len(x), len(x)))
    q = np.zeros(len(x))
    tau = np.broadcast_to(controls["tau"], (len(t),))
    for c, coef in zip(t, tau):
        E = (x[c[1:]]-x[c[0]]).T
        V = np.linalg.det(E)/6
        G = np.linalg.solve(E.T, np.eye(3)).T
        G = np.vstack((-G.sum(axis=0), G))
        A[np.ix_(c,c)] += V*coef*(G@G.T)
        q[c] += V/4
    q /= q.sum()
    # Perturb only pressure with zero volume mean, then recover the
    # original accepted pressure in the same gauge.
    rng = np.random.default_rng(seed)
    d = rng.uniform(-1,1,len(x))*max(peak(p),1e-3)
    d -= q@d
    guess = p+d
    base = pressure_rows(x,t,u,guess,ud,w,**controls)
    result, report = project_pressure(x,t,u,guess,ud,w,**controls)
    K = np.block([[A,q[:,None]],[q[None,:],np.zeros((1,1))]])
    delta = np.linalg.solve(K,np.r_[-base["residual"],0.])[:-1]
    oracle = guess+delta
    scale = max(peak(p),1e-3)
    np.testing.assert_allclose(result,p,rtol=0,atol=2e-9*scale)
    np.testing.assert_allclose(result,oracle,rtol=0,atol=2e-10*scale)
    if report["residual_before"] <= 100*report["residual_limit"]:
        raise ValueError("pressure perturbation did not exercise the correction")
    # A deliberately incompatible fixed-velocity flux must be rejected.
    # This is an algebraic negative control, not a new accepted solution.
    try:
        project_pressure(x,t,u+(x-x[0]),guess,ud,w,**controls)
    except PressureCompatibilityError as exc:
        rejected = dict(net_flux=exc.net_flux,limit=exc.limit)
    else:
        raise ValueError("incompatible fixed flux was accepted")
    return dict(report, seed=seed, accepted_pressure_max_abs_error=peak(result-p),
                independent_dense_max_abs_error=peak(result-oracle),
                independent_mean_error=abs(float(q@(result-guess))),
                incompatible_flux_rejection=rejected)
