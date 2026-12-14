"""Authenticated bounded nonlinear fluid history feasibility audit."""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from eonmesh.fluid_history_feasibility import solve_history, FluidFeasibilityError
from eonmesh.partition import _load
from tests import verify_joint_history_archive as joint
from tests import verify_bdf2_target_history_archive as history
from tests.verify_reduced_pressure_archive import layout,case_controls
from tests.fluid_history_oracle import quadrature_rows
from tests.verify_strict_current_archive import ARCHIVE_SHA256,SOURCE_RUN,ARTIFACT,SOLVER


def peak(a):
    return float(np.max(np.abs(a)))


def audit(root, *, rank_audit=False, compressed_audit=False):
    hist,base,candidate,operator=joint.audit(root,dual=True)
    if not all(base.get(k) for k in ('three_layer_reference_momentum_verified',
                                     'three_layer_current_momentum_verified','target_pressure_verified')):
        raise ValueError('authenticated dual-measure history required')
    r=root/'nonnested';new=_load(r/'target')
    domain,rows,_,_=layout(new)
    controls,loads=case_controls(r/'source-run/case.json')
    for i,k in enumerate(('points','cells','regions')):np.testing.assert_array_equal(new[i],candidate[k])
    ids=domain.global_ids
    np.testing.assert_array_equal(ids,candidate['fluid_node_ids'])
    keys=('physical','previous_physical','older_physical')
    layers=np.array([candidate[k][ids,:7] for k in keys])
    labels=('endpoint','previous','older')
    req=np.array([base['momentum'][k]['required_momentum'] for k in labels])
    scale=np.array([base['momentum'][k]['absolute_scale'] for k in labels])
    cap=np.intersect1d(rows['interface'],rows['fixed_velocity'])
    dt=hist['accepted_dts']
    args=(domain.points,domain.cells,layers,domain.faces,domain.tags,loads,cap,req,scale,dt[2],dt[1])
    saved=layers.copy()
    solved,rate,report=solve_history(*args,**controls)
    np.testing.assert_array_equal(saved,layers)
    fixed=np.unique(domain.faces)
    np.testing.assert_array_equal(solved[:,fixed,:3],layers[:,fixed,:3])
    np.testing.assert_array_equal(solved[:,:,4:7],layers[:,:,4:7])
    np.testing.assert_array_equal(solved[1:,:,3],layers[1:,:,3])
    np.testing.assert_array_equal(rate[fixed,:3],candidate['endpoint_fluid_velocity_rate'][fixed])
    np.testing.assert_array_equal(rate[:,4:7],candidate['endpoint_mesh_velocity'])
    if (report['rows'],report['variables'],report['integral_ranks'])!=(149,212,[2,2,2]):
        raise ValueError('pinned reduced feasibility dimensions differ')
    if report['iterations'][-1]['rank']!=148 or report['initial_row_peaks'][0]<1e-7:
        raise ValueError('unexpected pinned feasibility rank or trivial input')
    # Independent degree-two quadrature and BDF2 difference formula.
    pure=rows['pure_free_velocity']
    m,p,oracle_rate=quadrature_rows(domain.points,domain.cells,solved,
                        domain.faces,domain.tags,loads,dt[2],dt[1],**controls)
    residual=[peak(m[pure]),peak(p)]
    rate_difference=peak(oracle_rate[:,[0,1,2,4,5,6]]-rate[:,[0,1,2,4,5,6]])
    if max(residual)>report['residual_atol'] or rate_difference>1e-12:
        raise ValueError('independent physical quadrature or BDF2 rate audit failed')
    # Check original integrals independently from the nullspace basis.
    t=domain.cells;X=domain.points;V0=np.linalg.det(X[t[:,1:]]-X[t[:,:1]])/6
    integrals=[]
    for k,layer in enumerate(solved):
        x=X+layer[:,4:7];V=np.linalg.det(x[t[:,1:]]-x[t[:,:1]])/6
        values=np.stack((V0,V))@layer[t,:3].mean(1)
        err=np.abs(values-req[k])
        limit=5e-10*scale[k]+64*np.finfo(float).eps*scale[k].max(axis=1)[:,None]
        if np.any(err>limit):raise ValueError('independent physical integral audit failed')
        integrals.append(err.tolist())
    try:
        solve_history(*args,**controls,radius=1e-10,max_iterations=2)
    except FluidFeasibilityError as exc:
        negative=str(exc)
    else:raise ValueError('insufficient correction radius accepted')
    # A diagnostic candidate only; do not modify either accepted input.
    out={k:v.copy() for k,v in candidate.items()}
    for k,layer in zip(keys,solved):
        out[k][ids,:3]=layer[:,:3]
        if k=='physical':out[k][ids,3]=layer[:,3]
        mask=np.ones(out[k].shape,dtype=bool);mask[ids,:3]=False
        if k=='physical':mask[ids,3]=False
        np.testing.assert_array_equal(out[k][mask],candidate[k][mask])
    out['endpoint_fluid_velocity_rate']=rate[:,:3]
    out['endpoint_mesh_velocity']=rate[:,4:7]
    report.update(independent_quadrature_row_peaks=residual,independent_rate_difference=rate_difference,
                  independent_integral_absolute_errors=integrals,
                  fixed_trace_rate_max_abs_error=0.,insufficient_radius_rejection=negative,
                  shared_fluid_contribution_max_abs=peak(m[rows['shared_master']]),
                  shared_total_residual_audited=False,physical_case_rerun=False,
                  strict_current_continuation_verified=False)
    if rank_audit:
        from eonmesh.fluid_history_rank import diagnose_history
        rank=diagnose_history(domain.points,domain.cells,layers,solved,
                    domain.faces,domain.tags,loads,cap,dt[2],dt[1],**controls)
        H=rank['history_rate_map']
        if (H['variables'],H['rank'],H['invisible_directions'])!=(96,51,45):
            raise ValueError('pinned historical rate rank differs')
        if H['rank_sweep']!=[51]*4 or H['reconstruction_error']>1e-10:
            raise ValueError('historical rate rank stability failed')
        if (H['solution_invisible_coordinate_l2']>1e-10
                or max(rank['solution_coordinate_reconstruction_errors'])>1e-12
                or abs(rank['solution_normalized_correction_l2']-
                       report['iterations'][-1]['correction_l2'])>1e-10):
            raise ValueError('stored correction coordinate audit failed')
        for case in rank['cases'].values():
            f,c,e=(case[k] for k in ('full','compressed','endpoint_only'))
            if ((f['rows'],f['variables'],f['rank'])!=(149,212,148)
                    or (c['rows'],c['variables'],c['rank'])!=(149,167,148)
                    or (e['rows'],e['variables'],e['rank'])!=(149,116,116)
                    or f['rank_sweep']!=[148]*4 or c['rank_sweep']!=[148]*4):
                raise ValueError('pinned fluid tangent rank differs')
            if (case['constant_test_left_action_relative']>1e-12
                    or case['historical_null_action_relative']>1e-12
                    or case['compressed_gram_relative_error']>1e-12
                    or case['lifted_step_difference_l2']>1e-10):
                raise ValueError('history compression equivalence failed')
        b=rank['cases']['baseline']
        if (b['endpoint_only']['unresolved_l2']<=.1*b['full']['residual_l2']
                or b['full']['unresolved_l2']>1e-10):
            raise ValueError('pinned local endpoint-only obstruction differs')
        report['rank_diagnostic']=rank
    if compressed_audit:
        cs,cr,cp=solve_history(*args,**controls,compress_history=True)
        np.testing.assert_array_equal(saved,layers)
        np.testing.assert_array_equal(cs[:,fixed,:3],layers[:,fixed,:3])
        np.testing.assert_array_equal(cs[:,:,4:7],layers[:,:,4:7])
        np.testing.assert_array_equal(cs[1:,:,3],layers[1:,:,3])
        np.testing.assert_array_equal(cr[fixed,:3],candidate['endpoint_fluid_velocity_rate'][fixed])
        np.testing.assert_array_equal(cr[:,4:7],candidate['endpoint_mesh_velocity'])
        if (cp['rows'],cp['variables'],cp['full_variables'],cp['iterations'][-1]['rank'])!=(149,167,212,148):
            raise ValueError('pinned compressed feasibility dimensions differ')
        H=cp['history_compression']
        if H['rank']!=51 or H['invisible_directions']!=45:
            raise ValueError('pinned compressed historical rank differs')
        if (cp['row_family_scales']!=report['row_family_scales']
                or cp['residual_atol']!=report['residual_atol']
                or cp['integral_ranks']!=report['integral_ranks']
                or abs(cp['lifted_correction_l2']-report['lifted_correction_l2'])>1e-10):
            raise ValueError('compressed and original solve contracts differ')
        np.testing.assert_allclose(cs,solved,rtol=0,atol=1e-12)
        np.testing.assert_allclose(cr,rate,rtol=0,atol=1e-11)
        cm,cpp,cor=quadrature_rows(domain.points,domain.cells,cs,
                              domain.faces,domain.tags,loads,dt[2],dt[1],**controls)
        independent=[peak(cm[pure]),peak(cpp)]
        rate_error=peak(cor[:,[0,1,2,4,5,6]]-cr[:,[0,1,2,4,5,6]])
        if max(independent)>cp['residual_atol'] or rate_error>1e-12:
            raise ValueError('independent compressed quadrature or rate audit failed')
        errors=[]
        for k,layer in enumerate(cs):
            x=X+layer[:,4:7];V=np.linalg.det(x[t[:,1:]]-x[t[:,:1]])/6
            values=np.stack((V0,V))@layer[t,:3].mean(1)
            err=np.abs(values-req[k])
            limit=5e-10*scale[k]+64*np.finfo(float).eps*scale[k].max(axis=1)[:,None]
            if np.any(err>limit):raise ValueError('independent compressed integral audit failed')
            errors.append(err.tolist())
        try:
            solve_history(*args,**controls,compress_history=True,radius=1e-10,max_iterations=2)
        except FluidFeasibilityError as exc:
            rejected=str(exc)
        else:raise ValueError('compressed solver accepted insufficient radius')
        cp.update(independent_quadrature_row_peaks=independent,
                  independent_rate_difference=rate_error,independent_integral_absolute_errors=errors,
                  original_candidate_max_abs_difference=peak(cs-solved),
                  original_rate_max_abs_difference=peak(cr-rate),
                  insufficient_radius_rejection=rejected)
        # Retain the original uncompressed candidate as canonical evidence;
        # the optional compressed path is a separately audited algebraic solve.
        report['compressed_solver_audit']=cp
    return hist,base,report,out,operator


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--rank-audit',action='store_true')
    p.add_argument('--compressed-audit',action='store_true');a=p.parse_args()
    if history.digest(a.archive)!=ARCHIVE_SHA256:raise ValueError('pinned source archive differs')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.archive) as z:z.extractall(root)
        hist,base,report,out,operator=audit(root,rank_audit=a.rank_audit,compressed_audit=a.compressed_audit)
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/'fluid-feasible-history.npz',**out)
    np.savez_compressed(a.out/'older-cross-mass.npz',**operator)
    record=dict(format=1,source_run=SOURCE_RUN,artifact_id=ARTIFACT,archive_sha256=ARCHIVE_SHA256,
                solver_commit=SOLVER,history=hist,dual_base=base,feasibility=report,
                output_sha256={p.name:history.digest(p) for p in a.out.iterdir()},
                native_restart_compatible=False,physical_case_rerun=False,
                scope='fixed geometry, pure fluid momentum and pressure only; no solid/shared ALE residual balance')
    with (a.out/'fluid-feasibility.json').open('x') as f:json.dump(record,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(record,allow_nan=False),flush=True)


if __name__=='__main__':main()
