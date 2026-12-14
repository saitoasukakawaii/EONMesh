"""Independent target pressure-row recovery using three authenticated histories."""
import argparse
import itertools
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from eonmesh.stabilized_pressure_projection import project_pressure, PressureCompatibilityError
from eonmesh.target_pressure_projection import project_endpoint
from tests import verify_bdf2_target_history_archive as history
from tests.verify_strict_current_archive import ARCHIVE_SHA256, SOURCE_RUN, ARTIFACT, SOLVER


def peak(a):
    return float(np.max(np.abs(a)))


def fluid(state):
    t = state['cells'][state['regions'] == 10]
    ids = np.unique(t)
    q = state['physical'][ids]
    x = state['points'][ids] + q[:, 4:7]
    local = np.searchsorted(ids, t)
    V = np.linalg.det(x[local[:, 1:]]-x[local[:, :1]])/6
    if not np.isfinite(V).all() or np.any(V <= 0):
        raise ValueError('nonpositive current fluid geometry')
    return ids, x, local, q, V


def dense_oracle(x, t, u, pressure, ud, w, *, density, tau):
    """Assemble the full affine pressure equation independently of the solver."""
    A = np.zeros((len(x), len(x)))
    f = np.zeros(len(x))
    lump = np.zeros(len(x))
    for c, coef in zip(t, np.broadcast_to(tau, (len(t),))):
        E = (x[c[1:]]-x[c[0]]).T
        V = np.linalg.det(E)/6
        G = np.linalg.solve(E.T, np.eye(3)).T
        G = np.vstack((-G.sum(axis=0), G))
        Gu = u[c].T@G
        strong = density*(ud[c].mean(axis=0)+Gu@(u[c]-w[c]).mean(axis=0))
        f[c] += V*(np.trace(Gu)/4+coef*(G@strong))
        A[np.ix_(c,c)] += V*coef*(G@G.T)
        lump[c] += V/4
    weight = lump/lump.sum()
    K = np.block([[A, weight[:, None]], [weight[None, :], np.zeros((1,1))]])
    p = np.linalg.solve(K, np.r_[-f, weight@pressure])
    return p[:-1], A, f, weight


def audit(root):
    hist, sidecar, operator = history.audit(root)
    if (not hist['reference_third_history_verified'] or not hist['accepted_target_layers_unchanged']
            or hist['accepted_steps'] != [1,2,3] or hist['physical_case_rerun']):
        raise ValueError('authenticated three-layer reference history required')
    path = root/'nonnested'
    pipe = path/'target-1'/'pipeline'
    target = history.load(pipe/'reference/reference-state.npz')
    source = history.load(pipe/'source-neutral/reference-state.npz')
    cfg = json.loads((path/'source-run'/'case.json').read_text())
    fsi = cfg['fsi']
    if (cfg['time']['scheme'] != 'bdf2' or fsi['body'] != 'elastic'
            or fsi.get('stabilization_model','volume') != 'volume'
            or 'stabilization_tau' not in fsi or fsi.get('stabilization_time_scale') is not None
            or any(k in fsi['domains'] for k in ('rcr_outlet','rcr_outlets'))):
        raise ValueError('requires pinned fixed-tau conforming BDF2 case')
    controls = dict(density=fsi['density'], tau=fsi['stabilization_tau'])
    for k in ('points','cells','regions'):
        np.testing.assert_array_equal(target[k], sidecar[k])
    state = {k:target[k] for k in history.KEYS}
    older = dict(physical=sidecar['older_physical'],
                 solid_displacement=sidecar['older_displacement'])
    original = {k:v.copy() for k,v in state.items()}
    old_copy = {k:v.copy() for k,v in older.items()}
    dts = hist['accepted_dts']
    corrected, rate, report = project_endpoint(
        target['points'],target['cells'],target['regions'],state,older,
        dts[2],dts[1],**controls)
    ids, x, t, q, V = fluid(target)
    if (len(ids),len(t)) != (68,216):
        raise ValueError('unexpected pinned target fluid dimensions')
    np.testing.assert_array_equal(ids, report['fluid_node_ids'])
    np.testing.assert_array_equal(ids, sidecar['fluid_node_ids'])
    np.testing.assert_array_equal(rate[ids,:3],sidecar['endpoint_fluid_velocity_rate'])
    np.testing.assert_array_equal(rate[ids,4:7],sidecar['endpoint_mesh_velocity'])
    for k in state:
        np.testing.assert_array_equal(state[k], original[k])
        if k != 'physical':
            np.testing.assert_array_equal(corrected[k], original[k])
    for k in older:
        np.testing.assert_array_equal(older[k],old_copy[k])
    mask = np.ones(state['physical'].shape,dtype=bool)
    mask[ids,3] = False
    np.testing.assert_array_equal(corrected['physical'][mask],original['physical'][mask])
    p = corrected['physical'][ids,3]
    oracle,A,f,weight = dense_oracle(x,t,q[:,:3],q[:,3],rate[ids,:3],rate[ids,4:7],**controls)
    scale = max(peak(p),peak(q[:,3]),np.finfo(float).tiny)
    np.testing.assert_allclose(p,oracle,rtol=0,atol=2e-10*scale)
    full = peak(A@p+f)
    gauge = abs(float(weight@(p-q[:,3])))
    if (full > report['residual_limit'] or gauge > report['gauge_limit']
            or report['residual_before'] <= 100*report['residual_limit']):
        raise ValueError('independent target pressure audit failed')
    # Fixed velocity, geometry and rate do not mean the reference
    # projection already conserves current momentum. Report, do not
    # hide, that difference. This is not a momentum-correction gate.
    _, _, st, sq, sv = fluid(source)
    before = sv@sq[st,:3].mean(axis=1)
    after = V@q[t,:3].mean(axis=1)
    absolute = sv@np.abs(sq[st,:3]).mean(axis=1)
    signed_error = np.abs(after-before)/np.maximum(absolute,np.finfo(float).tiny)
    faces = np.sort(t[:,list(itertools.combinations(range(4),3))].reshape(-1,3),axis=1)
    faces,count = np.unique(faces,axis=0,return_counts=True)
    trace = np.unique(faces[count==1])
    if len(trace)!=50 or np.any(count>2):
        raise ValueError('unexpected target trace topology')
    try:
        project_pressure(x,t,q[:,:3]+(x-x[0]),q[:,3],rate[ids,:3],rate[ids,4:7],**controls)
    except PressureCompatibilityError as exc:
        negative = dict(net_flux=exc.net_flux,limit=exc.limit)
    else:
        raise ValueError('incompatible fixed target flux accepted')
    report.update(independent_dense_max_abs_difference=peak(p-oracle),
                  independent_full_row_max_abs=full,independent_mean_error=gauge,
                  fluid_trace_nodes=len(trace),trace_pressure_max_abs_change=peak(p[trace]-q[trace,3]),
                  current_momentum_relative_error=signed_error.tolist(),
                  incompatible_flux_rejection=negative,nonpressure_state_unchanged=True,
                  current_momentum_corrected=False,pressure_boundary_conditions_enforced=False,
                  strict_current_continuation_verified=False,physical_case_rerun=False)
    candidate = dict(format=np.array(1),fluid_node_ids=ids,
                     pressure=p,pressure_change=p-q[:,3],
                     endpoint_fluid_velocity_rate=rate[ids,:3],endpoint_mesh_velocity=rate[ids,4:7])
    return hist,report,sidecar,operator,candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    if history.digest(args.archive) != ARCHIVE_SHA256:
        raise ValueError('pinned accepted source ZIP differs')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(args.archive) as z:z.extractall(root)
        hist,report,sidecar,operator,candidate = audit(root)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/'older-reference.npz',**sidecar)
    np.savez_compressed(args.out/'older-cross-mass.npz',**operator)
    np.savez_compressed(args.out/'target-pressure.npz',**candidate)
    record = dict(format=1,source_run=SOURCE_RUN,artifact_id=ARTIFACT,archive_sha256=ARCHIVE_SHA256,
                  solver_commit=SOLVER,history=hist,pressure_projection=report,
                  target_uncondensed_pressure_rows_verified=True,
                  native_restart_compatible=False,physical_case_rerun=False,
                  strict_current_continuation_verified=False,
                  output_sha256={p.name:history.digest(p) for p in args.out.iterdir()},
                  scope='diagnostic endpoint pressure sidecar only; no prescribed pressure BC or joint momentum/FSI residual qualification')
    with (args.out/'target-pressure.json').open('x') as f:json.dump(record,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(record,allow_nan=False),flush=True)


if __name__=='__main__':main()
