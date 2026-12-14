"""Bounded current-ALE P1 velocity projection with incompressibility.

Weak P1 pressure moments or cellwise P0 divergence, exact prescribed
velocity trace and constant-density current momentum. Serial reference
solver; infeasible constraints are rejected rather than relaxed.
"""
import math

import numpy as np

from . import ale_velocity as ale
from . import p1_projection as p1
from .config import keys, number

# Dense rank-revealing Schur reference, not a production-scale solver.
_MAX_FREE_DOF = 3000
_MAX_CONSTRAINTS = 512
_MAX_DENSE_ENTRIES = 1500000


def settings(config):
    keys(config, (), ("density", "coverage_tolerance", "max_pairs",
                     "min_jacobian", "divergence_mode", "constraint_tolerance"))
    base = ale.settings({k: v for k, v in config.items()
                         if k not in ("divergence_mode", "constraint_tolerance")})
    mode = config.get("divergence_mode", "weak_p1")
    tol = number(config.get("constraint_tolerance", 1e-9), "constraint_tolerance")
    if mode not in ("weak_p1", "cellwise_p0") or not 1e-12 <= tol <= 1e-8:
        raise ValueError("invalid divergence mode or constraint tolerance")
    return dict(base, divergence_mode=mode, constraint_tolerance=tol)


class FixedTraceFluxError(ValueError):
    """A necessary fixed-trace compatibility condition is violated."""

    def __init__(self, report, level=None):
        self.report=report
        self.level=level
        suffix="" if level is None else " at "+level
        super().__init__("infeasible fixed-trace net flux"+suffix+
                         ": normalized lower bound %.17g exceeds %.17g" %
                         (report["normalized_flux_lower_bound"],report["constraint_tolerance"]))


def _fixed_trace_flux(geometry, velocity, scale, tolerance):
    """Independent exterior triangle integral; no pressure-row assembly.

    The volume-weighted average of either normalized divergence operator
    equals L*net_flux/(U*V). All interior contributions cancel. Hence
    its absolute value lower-bounds the maximum absolute divergence
    constraint residual for every velocity with the prescribed trace.
    """
    _,points,cells,_,_,analysis,_=geometry
    faces=analysis.faces[analysis.neighbors<0]
    owners=analysis.owners[analysis.neighbors<0]
    q=points[faces]
    normal=.5*np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    # Independently orient area vectors away from the adjacent cell.
    inward=points[cells[owners]].mean(axis=1)-q.mean(axis=1)
    sign=np.einsum("ij,ij->i",normal,inward)
    if not np.isfinite(sign).all() or np.any(sign==0):
        raise ValueError("invalid exterior triangle orientation for flux check")
    normal[sign>0]*=-1
    nodal=velocity[faces]/scale
    mean=nodal.mean(axis=1)
    terms=np.einsum("ij,ij->i",normal,mean)
    # Use a cancellation-aware floating-point margin. It is a numerical
    # diagnostic, not an exact-arithmetic interval certificate.
    magnitude=np.einsum("ij,ij->i",np.abs(normal),np.abs(nodal).mean(axis=1))
    volume=math.fsum(map(float,analysis.volumes))
    length=float(np.cbrt(volume))
    flux=math.fsum(map(float,terms))
    absolute_scale=math.fsum(map(float,magnitude))*length/volume
    normalized=flux*length/volume
    margin=128*np.finfo(float).eps*(absolute_scale+abs(normalized))
    lower=max(0.,abs(normalized)-margin)
    if not np.isfinite([volume,length,scale,flux,normalized,margin,flux*scale]).all():
        raise ValueError("nonfinite fixed-trace flux diagnostic")
    return dict(format=1,net_outward_flux=float(flux*scale),
                current_volume=volume,velocity_scale=float(scale),characteristic_length=length,
                normalized_signed_flux=float(normalized),roundoff_margin=float(margin),
                normalized_flux_lower_bound=float(lower),constraint_tolerance=tolerance,
                fixed_trace_compatible=bool(lower<=tolerance),
                scope="necessary fixed-trace zero-divergence condition only; not sufficient for feasibility")


def fixed_trace_flux_report(reference,current,cells,velocity,config=None):
    """Evaluate the necessary compatibility condition on one valid ALE mesh."""
    cfg=settings({} if config is None else config)
    geometry=ale._geometry(reference,current,cells,cfg)
    v=np.asarray(velocity)
    if v.shape!=(len(geometry[0]),3) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("invalid source velocity for fixed-trace flux check")
    v=v.astype(float)
    scale=float(np.max(np.abs(v))) or 1.
    return _fixed_trace_flux(geometry,v,scale,cfg["constraint_tolerance"])


def _divergence(points, cells, volumes, mode):
    """P1 spatial divergence and normalized pressure-moment operator.

    DOFs are node-major (ux,uy,uz). For weak P1, each row is
    integral(phi_i div(u)) / integral(phi_i); for P0, each cell
    has its exact constant divergence. Units are inverse length.
    """
    from scipy.sparse import coo_matrix

    x = points[cells]
    edges = x[:, 1:] - x[:, :1]
    # E grad(phi_j) = e_j for j=1,2,3.
    grad = np.linalg.inv(edges).transpose(0, 2, 1)
    grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
    if not np.isfinite(grad).all():
        raise ValueError("nonfinite current velocity gradients")
    cols = (3 * cells[:, :, None] + np.arange(3)).reshape(-1)
    cell = coo_matrix((grad.reshape(-1),
                       (np.repeat(np.arange(len(cells)), 12), cols)),
                      shape=(len(cells), 3 * len(points))).tocsr()
    if mode == "cellwise_p0":
        return cell, cell
    node = cells.ravel()
    weights = np.repeat(volumes / 4, 4)
    lump = np.bincount(node, weights=weights, minlength=len(points))
    if not np.isfinite(lump).all() or np.any(lump <= 0):
        raise ValueError("invalid pressure test-function measure")
    W = coo_matrix((weights / lump[node],
                    (node, np.repeat(np.arange(len(cells)), 4))),
                   shape=(len(points), len(cells))).tocsr()
    return W @ cell, cell


class ConstraintIncompatibilityError(ValueError):
    """A numerical left-nullspace witness precedes current overlap assembly."""

    def __init__(self, report):
        self.report = report
        super().__init__("infeasible or violated divergence/momentum constraints")


def _constraint_preflight(D, h, free, x, tolerance):
    """Test the unscaled equality rows before constructing any cross-mass.

    In exact arithmetic, F.T @ w = 0 and ||w||_1 = 1 imply
    ||F z - b||_inf >= |w.T @ b| for every free velocity z.
    Compute an approximate witness with a conservative numerical rank
    cutoff; reject only a separated, checked witness. This is not an
    exact-arithmetic infeasibility proof. An inconclusive check leaves the
    existing cross-mass, Schur solve and all final acceptance gates intact.
    """
    F = D[:, free].toarray()
    b = h - D @ x
    if not np.isfinite(F).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite divergence/momentum constraints")
    eps = np.finfo(float).eps
    if F.shape[1]:
        U, singular, _ = np.linalg.svd(F, full_matrices=False)
        scale = float(singular[0])
        cutoff = eps * max(F.shape) * scale
        active = singular > cutoff
        rank = int(active.sum())
        if rank == len(b):
            return
        V = U[:, active]
        residual = b - V @ (V.T @ b)
    else:
        scale, cutoff, rank = 0., 0., 0
        residual = b.copy()
    # Avoid normalizing cancellation noise from a consistent system.
    margin = 128 * eps * max(1., float(np.max(np.abs(b))))
    if float(np.max(np.abs(residual))) <= tolerance + margin:
        return
    norm = float(np.sum(np.abs(residual)))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("nonfinite constraint preflight residual")
    w = residual / norm
    objective = abs(float(w @ b))
    stationarity = float(np.max(np.abs(F.T @ w), initial=0.))
    stationarity_limit = 8 * (cutoff + eps * scale)
    if not np.isfinite([objective, stationarity, stationarity_limit]).all():
        raise ValueError("nonfinite constraint preflight witness")
    if (stationarity <= stationarity_limit
            and objective > tolerance + margin):
        raise ConstraintIncompatibilityError(dict(
            stage="before_current_overlap", numerical_dual_objective=objective,
            dual_stationarity=stationarity, dual_stationarity_limit=stationarity_limit,
            dual_l1_norm=float(np.sum(np.abs(w))), numerical_rank=rank,
            constraint_rows=len(b), free_dofs=len(free),
            constraint_tolerance=tolerance, roundoff_margin=float(margin),
            scope="floating-point left-nullspace witness; not exact-arithmetic proof"))


def _prepare(args, config, *, check_feasibility=True):
    from scipy.sparse import eye, kron, vstack

    cfg = settings({} if config is None else config)
    base = {k: v for k, v in cfg.items()
            if k not in ("divergence_mode", "constraint_tolerance")}
    # Reuse the previous ALE stage's geometry, reference coverage and
    # exact boundary correspondence, not its momentum-only solve.
    raw = ale._prepare(*args, base)
    _, old, new, v, ids, source_ids, _, operands, reference = raw
    n = len(new[0])
    rows = n if cfg["divergence_mode"] == "weak_p1" else len(new[2])
    free_nodes = np.setdiff1d(np.arange(n, dtype=np.intp), ids)
    ndof = 3 * len(free_nodes)
    nc = 3 + rows
    if (ndof > _MAX_FREE_DOF or nc > _MAX_CONSTRAINTS
            or ndof * nc > _MAX_DENSE_ENTRIES):
        raise ValueError("bounded divergence projection reference system exceeds work cap")

    # Use one velocity unit for all components, preserving the actual
    # Euclidean L2 objective and the coupling in spatial divergence.
    scale = float(np.max(np.abs(v)))
    if scale == 0:
        scale = 1.0
    trace_velocity=np.zeros((n,3))
    trace_velocity[ids]=v[source_ids]
    flux=_fixed_trace_flux(new,trace_velocity,scale,cfg["constraint_tolerance"])
    if not flux["fixed_trace_compatible"]:
        raise FixedTraceFluxError(flux)
    vn = v / scale
    operands = (*operands[:6], vn)
    fixed = vn[source_ids]
    data = p1._inputs(*operands, ids, fixed)
    # The equality constraints depend only on the two current meshes and
    # the prescribed trace, not on their cross-mass intersection. Use
    # exactly the same P1 material moment rows as the projection system.
    _, t, r, _, u, s, av, bv, labels, values, _, _, _ = data
    source_constraint, source_measure = p1._constraints(t, r, av, len(old[0]), labels)
    B, target_measure = p1._constraints(u, s, bv, n, labels)
    required = (source_constraint @ values) * (source_measure / target_measure)[:, None]
    vol = new[5].volumes
    length = float(np.cbrt(vol.sum()))
    if not np.isfinite(length) or length <= 0:
        raise ValueError("invalid current characteristic length")
    G, cell = _divergence(new[1], new[2], vol, cfg["divergence_mode"])
    # The first three rows are current mean momentum per unit density;
    # the remaining rows are dimensionless divergence moments.
    D = vstack((kron(B, eye(3, format="csr"), format="csr"), length * G),
               format="csr")
    h = np.r_[required.ravel(), np.zeros(rows)]
    free = (3 * free_nodes[:, None] + np.arange(3)).ravel()
    prescribed = (3 * ids[:, None] + np.arange(3)).ravel()
    x = np.zeros((n, 3))
    x[ids] = fixed
    if check_feasibility:
        _constraint_preflight(D, h, free, x.ravel(), cfg["constraint_tolerance"])
    overlap = p1.build_projection(*operands[:6], tolerance=cfg["coverage_tolerance"],
                                  max_pairs=cfg["max_pairs"])
    mass, rhs, _, _, _, info = p1._system(data, overlap)
    A = kron(mass, eye(3, format="csr"), format="csr")
    return dict(cfg=cfg, old=old, new=new, v=v, ids=ids, source_ids=source_ids,
                scale=scale, length=length, A=A, D=D, h=h, rhs=rhs.ravel(),
                free=free, prescribed=prescribed, x=x.ravel(), G=G, cell=cell,
                reference=reference, current=info)


def _physical(system, target):
    cfg, old, new, v = (system[k] for k in ("cfg", "old", "new", "v"))
    rho = cfg["density"]

    def integral(g, u):
        vol = g[5].volumes
        values = u[g[2]]
        mass = rho * float(vol.sum())
        impulse = rho * (vol @ values.mean(axis=1))
        magnitude = rho * (vol @ np.abs(values).mean(axis=1))
        energy = rho * .5 * float(vol @ (
            (np.sum(values**2, axis=(1, 2)) +
             np.sum(values.sum(axis=1)**2, axis=1)) / 20))
        if not np.isfinite(np.r_[mass, impulse, magnitude, energy]).all() or mass <= 0:
            raise ValueError("invalid current physical integral")
        return mass, impulse, magnitude, energy

    m0, p0, a0, e0 = integral(old, v)
    m1, p1_, a1, e1 = integral(new, target)
    dm = abs(m1 / m0 - 1)
    error = np.abs(p1_ - p0)
    # A previously zero component can legitimately acquire a signed
    # cancellation field through divergence coupling. Its momentum
    # residual is scaled by the larger absolute integral, not by another
    # velocity component or the vanishing signed integral.
    mag = np.maximum(a0, a1)
    if (not np.isfinite(error).all() or dm > cfg["coverage_tolerance"]
            or np.any(error > (cfg["coverage_tolerance"] + 1e-12) * mag)):
        raise ValueError("current mass or momentum conservation failed")
    return dict(mass_before=m0, mass_after=m1, mass_relative_error=dm,
                momentum_before=p0.tolist(), momentum_after=p1_.tolist(),
                momentum_relative_error=np.divide(error, mag, out=np.zeros(3),
                                                   where=mag > 0).tolist(),
                kinetic_energy_before=e0, kinetic_energy_after=e1,
                kinetic_energy_change=e1-e0)


def _audit(system, target, multipliers):
    cfg, A, D, h, rhs, free, scale = (system[k] for k in
        ("cfg", "A", "D", "h", "rhs", "free", "scale"))
    w, lam = np.asarray(target), np.asarray(multipliers)
    n = len(system["new"][0])
    ids, source_ids, v = (system[k] for k in ("ids", "source_ids", "v"))
    if (w.shape != (n, 3) or lam.shape != h.shape
            or w.dtype.kind not in "iuf" or lam.dtype.kind not in "iuf"
            or not np.isfinite(w).all() or not np.isfinite(lam).all()
            or not np.array_equal(w[ids], v[source_ids])):
        raise ValueError("invalid divergence candidate or changed prescribed trace")
    w = w.astype(float)
    x = (w / scale).ravel()
    residual = D @ x - h
    tol = cfg["constraint_tolerance"]
    if not np.isfinite(residual).all() or np.max(np.abs(residual)) > tol:
        raise ValueError("infeasible or violated divergence/momentum constraints")
    r = A @ x - rhs + D.T @ lam
    lump = np.asarray(A.sum(axis=1)).ravel()
    if not np.isfinite(lump).all() or np.any(lump <= 0):
        raise ValueError("invalid velocity test-function measure")
    kkt = float(np.max(np.abs(r[free]) / lump[free])) if len(free) else 0.
    if not np.isfinite(kkt) or kkt > 10 * tol:
        raise ValueError("divergence projection free-row KKT residual failed")
    cell_div = system["cell"] @ w.ravel()
    pressure_div = system["G"] @ w.ravel()
    volume = system["new"][5].volumes
    rms = float(np.sqrt((volume / volume.sum()) @ (cell_div**2)))
    if not np.isfinite(np.r_[cell_div, pressure_div, rms]).all():
        raise ValueError("nonfinite physical divergence")
    report = _physical(system, w)
    report.update(format=1, settings=cfg, pressure_rows=len(h)-3,
                  free_velocity_dofs=len(free), prescribed_trace_nodes=len(ids),
                  normalized_momentum_constraint_error=float(np.max(np.abs(residual[:3]))),
                  normalized_divergence_constraint_error=float(np.max(np.abs(residual[3:]))),
                  normalized_free_row_kkt_error=kkt,
                  max_abs_pressure_test_divergence=float(np.max(np.abs(pressure_div))),
                  max_abs_cell_divergence=float(np.max(np.abs(cell_div))),
                  rms_cell_divergence=rms,
                  reference_coverage=system["reference"],
                  current_coverage=system["current"],
                  native_restart_compatible=False,
                  scope="bounded constant-density current P1 velocity; prescribed trace and discrete divergence")
    return report


def project(old_reference, old_current, old_cells, new_reference, new_current,
            new_cells, velocity, config=None):
    """Return target velocity, KKT multipliers and numerical evidence.

    Constraint multipliers correspond to the unscaled dimensionless
    rows, ordered as three momentum rows then pressure-test rows.
    """
    from scipy.sparse.linalg import splu

    system = _prepare((old_reference, old_current, old_cells, new_reference,
                       new_current, new_cells, velocity), config)
    A, D, h, rhs, free, prescribed, x = (system[k] for k in
        ("A", "D", "h", "rhs", "free", "prescribed", "x"))
    x = x.copy()
    lam = np.zeros(len(h))
    rank = 0
    if len(free):
        H = A[free][:, free].tocsc()
        F = D[:, free].tocsr()
        g = rhs[free] - A[free][:, prescribed] @ x[prescribed]
        b = h - D[:, prescribed] @ x[prescribed]
        # Downscale large rows only. A weak pressure hat function on
        # interior support can have an identically zero free gradient
        # coupling by integration by parts. Floating cancellation leaves
        # O(eps) coefficients: scaling those to unit norm invents a
        # spurious constraint. Do not amplify any small or zero row.
        # All original rows remain in the final feasibility gate.
        row = np.sqrt(np.asarray(F.multiply(F).sum(axis=1)).ravel())
        if not np.isfinite(row).all():
            raise ValueError("nonfinite divergence constraint row norm")
        row = np.maximum(row, 1.0)
        Q = F.multiply((1 / row)[:, None]).tocsr()
        b = b / row
        try:
            factor = splu(H)
            z = factor.solve(g)
            W = factor.solve(Q.T.toarray())
        except RuntimeError as exc:
            raise ValueError("free velocity mass factorization failed") from exc
        S = Q @ W
        S = .5 * (S + S.T)
        eigen, basis = np.linalg.eigh(S)
        cutoff = max(float(eigen[-1]), 0.) * 1e-12
        if np.any(eigen < -max(cutoff, 1e-14)):
            raise ValueError("nonpositive divergence constraint Schur operator")
        active = eigen > cutoff
        rank = int(active.sum())
        mu = np.zeros(len(h))
        if rank:
            V = basis[:, active]
            mu = V @ ((V.T @ (Q @ z - b)) / eigen[active])
        x[free] = z - W @ mu
        lam = mu / row
    out = x.reshape(-1, 3) * system["scale"]
    out[system["ids"]] = system["v"][system["source_ids"]]
    report = _audit(system, out, lam)
    report["constraint_rank"] = rank
    report["constraint_rows"] = len(h)
    return out, lam, report


def verify(old_reference, old_current, old_cells, new_reference, new_current,
           new_cells, velocity, target, multipliers, config=None):
    """Rebuild both overlaps and check constraints/KKT without a global solve."""
    system = _prepare((old_reference, old_current, old_cells, new_reference,
                       new_current, new_cells, velocity), config, check_feasibility=False)
    return _audit(system, target, multipliers)
