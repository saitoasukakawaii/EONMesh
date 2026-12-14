"""MESH-53: couple current velocity correction to a neutral FSI candidate.

Conforming two-material Tet4, identical tagged traces and accepted time
levels. Retains the upstream reference candidate's pressure, solid velocity
and displacement fields. Corrects only fluid velocity in the current
configuration, for endpoint and (BDF2) previous accepted state separately.
This does not import a native checkpoint or establish time-discrete balance.
"""
import numpy as np

from . import divergence_projection as dp
from .config import keys, number
from .conservative_remap import build_map
from .domains import interface_pairs, split
from .native_state import POINT_BASE, BDF
from .quality import analyze


def settings(config):
    keys(config, (), ("fluid", "solid_density", "reference_integral_tolerance"))
    fluid = dp.settings(config.get("fluid", {}))
    rho = number(config.get("solid_density", 1.0), "solid_density")
    tol = number(config.get("reference_integral_tolerance", 1e-8),
                 "reference_integral_tolerance")
    if tol > 1e-8:
        raise ValueError("reference integral tolerance exceeds bound")
    return dict(fluid=fluid, solid_density=rho, reference_integral_tolerance=tol)


def _schema(scheme):
    if scheme not in ("backward_euler", "bdf2"):
        raise ValueError("kinematic correction supports only BE/BDF2 accepted histories")
    return dict(POINT_BASE, **(BDF if scheme == "bdf2" else {}))


def _levels(scheme):
    _schema(scheme)
    levels = [("endpoint", "physical", "solid_displacement")]
    if scheme == "bdf2":
        levels.append(("previous", "previous_physical", "previous_displacement"))
    return levels


def _mesh(data):
    """Recompute topology; do not trust a caller-provided Analysis."""
    X, t, r, cached, tags, anatomy = data
    X, t, r, tags = map(np.asarray, (X, t, r, tags))
    if anatomy is not None or set(r.tolist()) != {10, 20} or len(t) > 1000000:
        raise ValueError("expected pure conforming two-material Tet4")
    a = analyze(X, t, r)
    if (tags.dtype.kind not in "iu" or tags.shape != (len(a.faces),)
            or any(not np.array_equal(getattr(a, k), getattr(cached, k))
                   for k in ("faces", "owners", "neighbors"))):
        raise ValueError("stale topology or invalid physical boundary tags")
    f, s = split(X.astype(float), t, r, a, tags)
    pairs = interface_pairs(f, s) - 1
    shared = f.global_ids[pairs[:, 0]]
    if not np.array_equal(shared, s.global_ids[pairs[:, 1]]):
        raise ValueError("inconsistent shared FSI node identity")
    return dict(X=X.astype(float), cells=t, regions=r, analysis=a,
                fluid=f, solid=s, shared=shared)


def _trace(old, new, name):
    """Preserve material-side physical labels and oriented triangles."""
    def signature(d):
        points = [tuple(p) for p in d.points]
        ids = np.unique(d.faces)
        nodes = {points[i]: int(i) for i in ids}
        def oriented(face):
            row = [points[i] for i in face]
            k = min(range(3), key=row.__getitem__)
            return tuple(row[k:] + row[:k])
        faces = {(int(tag), oriented(face)) for tag, face in zip(d.tags, d.faces)}
        if len(nodes) != len(ids) or len(faces) != len(d.faces):
            raise ValueError("ambiguous tagged material trace")
        return nodes, faces
    a, b = old[name], new[name]
    sa, fa = signature(a)
    sb, fb = signature(b)
    if sa.keys() != sb.keys() or fa != fb:
        raise ValueError("changed oriented tagged material trace: " + name)
    ids = np.array(sorted(sb.values()), dtype=np.intp)
    match = np.array([sa[tuple(b.points[i])] for i in ids], dtype=np.intp)
    return a.global_ids[match], b.global_ids[ids]


def _fields(mesh, fields, scheme):
    schema = _schema(scheme)
    if not isinstance(fields, dict) or set(fields) != set(schema):
        raise ValueError("unexpected BE/BDF2 neutral field schema")
    result = {}
    n = len(mesh["X"])
    for k, width in schema.items():
        q = np.asarray(fields[k])
        if q.shape != (n, width) or q.dtype != np.dtype(np.float64) or not np.isfinite(q).all():
            raise ValueError("invalid float64 neutral field " + k)
        result[k] = q
    fluid = mesh["fluid"].global_ids
    solid = mesh["solid"].global_ids
    outside_f = np.setdiff1d(np.arange(n), fluid)
    outside_s = np.setdiff1d(np.arange(n), solid)
    shared = mesh["shared"]
    for _, key, disp in _levels(scheme):
        q, d = result[key], result[disp]
        if (np.any(q[outside_f, :7] != 0) or np.any(q[outside_s, 7:10] != 0)
                or np.any(d[outside_s] != 0)):
            raise ValueError("nonzero inactive neutral material slot")
        # Exact equality deliberately rejects rather than averages the
        # upstream traces. Both domains refer to the same global nodes.
        if (not np.array_equal(q[shared, :3], q[shared, 7:10])
                or not np.array_equal(q[shared, 4:7], d[shared])):
            raise ValueError("FSI interface velocity or displacement mismatch")
    return result


def _measure(mesh, name):
    d = mesh[name]
    return mesh["analysis"].volumes[mesh["regions"] == d.region]


def _reference_integral(a, b, v, w, av, bv, tol):
    va, vb = v[a.cells], w[b.cells]
    before, after = av @ va.mean(axis=1), bv @ vb.mean(axis=1)
    magnitude = av @ np.abs(va).mean(axis=1)
    error = np.abs(after - before)
    if (not np.isfinite(np.r_[before, after, magnitude, error]).all()
            or np.any(error > tol * magnitude)):
        raise ValueError("preserved reference field integral differs")
    return np.divide(error, magnitude, out=np.zeros_like(error),
                     where=magnitude > 0).tolist()


def _prepare(old, new, source, candidate, scheme, config):
    cfg = settings({} if config is None else config)
    a, b = _mesh(old), _mesh(new)
    src, proposed = _fields(a, source, scheme), _fields(b, candidate, scheme)
    trace = {name: _trace(a, b, name) for name in ("fluid", "solid")}
    # Both material reference domains must actually cover the same volume.
    # The fluid velocity backend will additionally check current overlap.
    controls = cfg["fluid"]
    coverage = {}
    for name in ("fluid", "solid"):
        left, right = a[name], b[name]
        coverage[name] = build_map(
            left.points, left.cells, np.full(len(left.cells), left.region),
            right.points, right.cells, np.full(len(right.cells), right.region),
            tolerance=controls["coverage_tolerance"],
            max_pairs=controls["max_pairs"]).validate()

    reports = {}
    for level, key, disp in _levels(scheme):
        report = {}
        for name in ("fluid", "solid"):
            left, right = a[name], b[name]
            oi, ni = trace[name]
            slot = slice(0, 7) if name == "fluid" else slice(7, 10)
            if not np.array_equal(src[key][oi, slot], proposed[key][ni, slot]):
                raise ValueError("changed prescribed boundary field: " + level + "/" + name)
            if name == "solid" and not np.array_equal(src[disp][oi], proposed[disp][ni]):
                raise ValueError("changed prescribed solid displacement: " + level)
            # Fluid velocity is replaced by the current projection; pressure
            # and displacement, and all solid fields, retain their reference
            # candidate and must independently conserve reference integrals.
            fields = ([(key, slice(3, 7))] if name == "fluid"
                      else [(key, slice(7, 10)), (disp, slice(None))])
            for field, part in fields:
                label = "pressure_mesh_displacement" if name == "fluid" else (
                    "solid_velocity" if field == key else "solid_displacement")
                report[label] = _reference_integral(
                    left, right, src[field][left.global_ids, part],
                    proposed[field][right.global_ids, part],
                    _measure(a, name), _measure(b, name),
                    cfg["reference_integral_tolerance"])
        reports[level] = report
    return cfg, a, b, src, proposed, coverage, reports


def _current(mesh, fields, key, disp, cfg):
    """Assemble one continuous deformed geometry and audit both materials."""
    X = mesh["X"]
    q = fields[key]
    f, s = mesh["fluid"], mesh["solid"]
    x = X.copy()
    x[f.global_ids] += q[f.global_ids, 4:7]
    # Do not add displacement twice at the shared nodes.
    x[s.global_ids] = X[s.global_ids] + fields[disp][s.global_ids]
    current = analyze(x, mesh["cells"], mesh["regions"])
    J = current.volumes / mesh["analysis"].volumes
    if not np.isfinite(J).all() or np.any(J < cfg["fluid"]["min_jacobian"]):
        raise ValueError("FSI current deformation Jacobian below minimum")
    return x, current, J


def fixed_trace_preflight(data,fields,scheme,config=None):
    """Check every accepted history before any nonnested projection.

    For strict current transfer the complete oriented current material
    trace must stay fixed. Thus a source incompatibility rules out all
    eligible targets. Passing this test does not establish full KKT
    feasibility, current momentum compatibility, or native restart.
    """
    cfg=settings({} if config is None else config)
    mesh=_mesh(data);src=_fields(mesh,fields,scheme)
    fluid=mesh["fluid"];levels={}
    for level,key,disp in _levels(scheme):
        x,_,_=_current(mesh,src,key,disp,cfg)
        levels[level]=dp.fixed_trace_flux_report(fluid.points,x[fluid.global_ids],
            fluid.cells,src[key][fluid.global_ids,:3],cfg["fluid"])
    return dict(format=1,scheme=scheme,settings=cfg,levels=levels,
                fixed_trace_compatible=all(r["fixed_trace_compatible"] for r in levels.values()),
                native_restart_compatible=False,physical_continuation_verified=False)


def _solid_report(a, b, x, y, ac, bc, aj, bj, source, target, cfg):
    left, right = a["solid"], b["solid"]
    controls = cfg["fluid"]
    # A closed solid trace with positive cells is not by itself an
    # overlap proof. Rebuild its current overlap as well.
    coverage = build_map(
        x[left.global_ids], left.cells, np.full(len(left.cells), 20),
        y[right.global_ids], right.cells, np.full(len(right.cells), 20),
        tolerance=controls["coverage_tolerance"],
        max_pairs=controls["max_pairs"]).validate()
    rho = cfg["solid_density"]
    def integral(mesh, q):
        d = mesh["solid"]
        v = _measure(mesh, "solid")
        u = q[d.global_ids, 7:10][d.cells]
        impulse = rho * (v @ u.mean(axis=1))
        magnitude = rho * (v @ np.abs(u).mean(axis=1))
        energy = rho * .5 * float(v @ ((np.sum(u*u, axis=(1, 2)) +
                  np.sum(u.sum(axis=1)**2, axis=1)) / 20))
        mass = rho * float(v.sum())
        if not np.isfinite(np.r_[impulse, magnitude, energy, mass]).all() or mass <= 0:
            raise ValueError("nonfinite solid reference mechanics integral")
        return impulse, magnitude, energy, mass
    p, mag, e0, m0 = integral(a, source)
    q, _, e1, m1 = integral(b, target)
    error = np.abs(q-p)
    tol = cfg["reference_integral_tolerance"]
    va = ac.volumes[a["regions"] == 20].sum()
    vb = bc.volumes[b["regions"] == 20].sum()
    dv = abs(vb/va-1)
    if (np.any(error > tol * mag) or abs(m1/m0-1) > tol
            or not np.isfinite(dv) or dv > controls["coverage_tolerance"]):
        raise ValueError("solid reference momentum, mass or current volume differs")
    return dict(reference_mass_before=m0, reference_mass_after=m1,
                reference_momentum_before=p.tolist(), reference_momentum_after=q.tolist(),
                reference_momentum_relative_error=np.divide(
                    error, mag, out=np.zeros_like(error), where=mag>0).tolist(),
                reference_kinetic_energy_change=e1-e0,
                current_volume_relative_error=float(dv),
                min_jacobian_before=float(aj[a["regions"] == 20].min()),
                min_jacobian_after=float(bj[b["regions"] == 20].min()),
                current_coverage=coverage)


def _run(old, new, source, candidate, scheme, config, saved=None, evidence=None):
    cfg, a, b, src, proposal, coverage, reference = _prepare(
        old, new, source, candidate, scheme, config)
    if (saved is None) != (evidence is None):
        raise ValueError("offline correction requires both candidate and multipliers")
    result = {k: v.copy() for k, v in proposal.items()}
    if saved is not None:
        audited = _fields(b, saved, scheme)
        expected_keys = {name + "_multipliers" for name, _, _ in _levels(scheme)}
        if not isinstance(evidence, dict) or set(evidence) != expected_keys:
            raise ValueError("unexpected FSI correction evidence schema")
        for _, key, disp in _levels(scheme):
            if (not np.array_equal(audited[key][:, 3:], proposal[key][:, 3:])
                    or not np.array_equal(audited[disp], proposal[disp])):
                raise ValueError("preserved pressure, solid velocity or displacement changed")
    retained, reports = {}, {}
    for level, key, disp in _levels(scheme):
        x, ac, aj = _current(a, src, key, disp, cfg)
        y, bc, bj = _current(b, proposal, key, disp, cfg)
        f, g = a["fluid"], b["fluid"]
        args = (f.points, x[f.global_ids], f.cells, g.points, y[g.global_ids],
                g.cells, src[key][f.global_ids, :3])
        name = level + "_multipliers"
        if saved is None:
            try:
                v, lam, fluid = dp.project(*args, cfg["fluid"])
            except dp.FixedTraceFluxError as exc:
                raise dp.FixedTraceFluxError(exc.report,level) from exc
        else:
            v, lam = audited[key][g.global_ids, :3], evidence[name]
            fluid = dp.verify(*args, v, lam, cfg["fluid"])
        result[key][g.global_ids, :3] = v
        retained[name] = np.asarray(lam).copy()
        # Enforce actual corrected trace, not only the reference proposal.
        shared = b["shared"]
        if (not np.array_equal(result[key][shared, :3], result[key][shared, 7:10])
                or not np.array_equal(result[key][shared, 4:7], result[disp][shared])):
            raise ValueError("corrected FSI interface kinematics differ")
        solid = _solid_report(a, b, x, y, ac, bc, aj, bj, src[key],
                              result[key], cfg)
        reports[level] = dict(fluid=fluid, solid=solid, reference=reference[level],
                              interface_nodes=len(shared),
                              interface_velocity_max_abs_jump=0.,
                              interface_displacement_max_abs_jump=0.)
    _fields(b, result, scheme)
    if saved is not None and any(not np.array_equal(result[k], audited[k]) for k in result):
        raise ValueError("offline FSI correction field differs")
    return result, retained, dict(format=1, scheme=scheme, settings=cfg,
        reference_coverage=coverage, levels=reports, native_restart_compatible=False,
        scope="BE/BDF2 neutral current velocity correction; upstream reference candidate required")


def project(old, new, source, candidate, scheme, config=None):
    """Return corrected neutral fields, retained multipliers and diagnostics."""
    return _run(old, new, source, candidate, scheme, config)


def verify(old, new, source, candidate, scheme, result, evidence, config=None):
    """Rebuild geometry and KKT evidence without repeating a global solve."""
    return _run(old, new, source, candidate, scheme, config,
                saved=result, evidence=evidence)[2]
