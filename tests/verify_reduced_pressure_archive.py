"""Pinned EONSim natural pressure and reduced layout audit, no solver rerun."""
import argparse
import csv
import json
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np

from eonmesh import fsi_reference_projection as ref
from eonmesh.native_state import generation, read
from eonmesh.partition import _load
from eonmesh.stabilized_continuity import bdf_rate
from eonmesh.reduced_pressure_audit import (conforming_rows, conforming_alias,
    momentum_rows, constant_pressure_action, gauge_diagnostic)
from tests import verify_bdf2_target_history_archive as history
from tests import verify_joint_history_archive as joint
from tests.verify_strict_current_archive import ARCHIVE_SHA256,SOURCE_RUN,ARTIFACT,SOLVER

NATIVE=dict(scheme='bdf2',rcr_count=0)


def peak(a):
    return float(np.max(np.abs(a)))


def case_controls(path):
    cfg=json.loads(path.read_text())
    f=cfg['fsi'];d=f['domains']
    def constraints(tags):
        return [dict(tag=k,components=[0,1,2]) for k in tags]
    if (cfg['time']['scheme']!='bdf2' or f['body']!='elastic' or f['inlet']['tag']!=1
            or d['fluid_region']!=10 or d['solid_region']!=20
            or d['fluid_interface']!=3 or d['solid_interface']!=13
            or d['pressure_tags']!=[2] or d['fluid_constraints']!=[]
            or d['mesh_constraints']!=constraints([1,2])
            or d['solid_constraints']!=constraints([11,12])
            or set(d)!={'fluid_constraints','fluid_interface','fluid_region','match_tolerance',
                        'mesh_constraints','pressure_tags','solid_constraints','solid_interface',
                        'solid_mesh','solid_region'}
            or f.get('stabilization_model','volume')!='volume'
            or f.get('stabilization_time_scale') is not None
            or f.get('grad_div_viscosity',0)!=0 or f.get('backflow_stabilization',0)!=0
            or 'stabilization_tau' not in f
            or any(k in f for k in ('pressure_waveform','pressure_wave','wall_supports'))):
        raise ValueError('unsupported pinned natural pressure configuration')
    return dict(density=f['density'],viscosity=f['viscosity'],tau=f['stabilization_tau']),{2:f['pressure']}


def layout(data):
    d=ref._domains(data);a,b=d['fluid'],d['solid']
    solid_fixed=b.global_ids[np.unique(b.faces[np.isin(b.tags,[11,12])])]
    cap=np.flatnonzero(np.isin(a.global_ids,solid_fixed))
    rows=conforming_rows(a.cells,a.faces,a.tags,cap,inlet_tag=1,pressure_tags=[2])
    counts={k:len(v) for k,v in rows.items()}
    if counts!=dict(pressure=68,pressure_boundary=17,fixed_velocity=25,
                    shared_master=16,pure_free_velocity=27,interface=32):
        raise ValueError('unexpected pinned pressure and velocity row counts')
    mesh_fixed=a.global_ids[np.unique(a.faces[np.isin(a.tags,[1,2])])]
    alias=conforming_alias(len(data[0]),a.global_ids,b.global_ids,rows,solid_fixed,mesh_fixed)
    return a,rows,alias,counts


def native_vectors(bundle,partition,checkpoint,data,alias,steps):
    """Rebuild owned and ghost ordering from independent physical aliases.

    Use the native reader for geometry, owned/ghost field and clock audit;
    read the archived reduced dataset directly (not a solver import).
    """
    paths=sorted((generation(p)[1]['step'],p) for p in checkpoint.iterdir()
                 if p.name.startswith('generation_'))
    if [k for k,_ in paths]!=steps:raise ValueError('archived reduced steps differ')
    points=data[0]
    lookup={tuple(p):i for i,p in enumerate(points)}
    flat=alias.ravel()
    independent=np.arange(flat.size)==flat
    number=np.full(flat.size,-1,dtype=np.int64)
    parts=[];offset=0
    for file in sorted(partition.glob('rank_*.h5')):
        with h5py.File(file) as h:
            meta=h['meta'][:];rank=int(meta[1]);own=int(meta[3])
            ids=np.array([lookup[tuple(p)] for p in h['coordinates'][:].reshape(-1,3)])
            slots=(ids[:own,None]*10+np.arange(10)).ravel()
            active=slots[independent[slots]]
            if np.any(number[active]>=0):raise ValueError('duplicate owned reduced representative')
            number[active]=np.arange(offset,offset+len(active))
            parts.append((rank,ids,active,offset));offset+=len(active)
    counts=[len(p[2]) for p in parts]
    if offset!=347 or offset!=int(independent.sum()) or counts not in ([347],[218,129]):
        raise ValueError('pinned reduced ownership differs')
    if np.any(number[independent]<0):raise ValueError('missing reduced representatives')
    records=[];states=[];dts=[]
    for step,gen in paths:
        native_data,state,receipt=read(bundle,partition,gen,NATIVE)
        for a,b in zip(native_data[:3],data[:3]):np.testing.assert_array_equal(a,b)
        if receipt['checkpoint']['step']!=step:raise ValueError('native step differs')
        dts.append(float(receipt['global_state']['time_metadata'][0]))
        states.append(state)
        owned=np.zeros(offset)
        stored={}
        for rank,ids,active,begin in parts:
            with h5py.File(gen/f'state_rank{rank}.h5') as h:
                physical=h['physical'][:].reshape(-1,10)
                np.testing.assert_array_equal(physical,state['physical'][ids])
                pos={int(i):k for k,i in enumerate(ids)}
                wanted=np.array([physical[pos[int(s//10)],s%10] for s in active])
                owned[begin:begin+len(active)]=wanted
                stored[rank]=h['reduced'][:]
        errors=[];sizes=[]
        for rank,ids,active,begin in parts:
            local=alias[ids].ravel();g=number[local[local>=0]]
            if np.any(g<0):raise ValueError('unmapped reduced alias')
            ghost=np.unique(g[(g<begin)|(g>=begin+len(active))])
            wanted=owned[np.r_[np.arange(begin,begin+len(active)),ghost]]
            np.testing.assert_array_equal(wanted,stored[rank])
            errors.append(peak(wanted-stored[rank]));sizes.append(len(wanted))
        records.append(dict(step=step,checkpoint_manifest_sha256=receipt['checkpoint']['manifest_sha256'],
                            local_vector_sizes=sizes,max_abs_errors=errors))
    return dict(global_independent=offset,owned_counts=counts,checkpoints=records),states,dts


def residual(domain,rows,physical,rate,controls,loads):
    ids=domain.global_ids;q=physical[ids];x=domain.points+q[:,4:7]
    args=(x,domain.cells,q[:,:3],q[:,3],rate[ids,:3],rate[ids,4:7],domain.faces,domain.tags,loads)
    terms=momentum_rows(*args,**controls)
    action=constant_pressure_action(x,domain.cells)
    shifted=list(args);shifted[3]=q[:,3]+1.
    plus=momentum_rows(*shifted,**controls)
    np.testing.assert_allclose(plus['momentum']-terms['momentum'],action,rtol=1e-12,atol=2e-15)
    np.testing.assert_allclose(plus['pressure_rows'],terms['pressure_rows'],rtol=0,atol=2e-15)
    report=gauge_diagnostic(terms['momentum'],action,rows['pure_free_velocity'])
    p=q[rows['pressure_boundary'],3]
    report.update(pressure_row_max_abs=peak(terms['pressure_rows']),
                  natural_pressure_nodal_range=[float(p.min()),float(p.max())],
                  shared_fluid_contribution_max_abs=peak(terms['momentum'][rows['shared_master']]),
                  shared_total_residual_audited=False)
    if report['pure_free_constant_action_l2']<=1e-6:
        raise ValueError('natural traction constant pressure coupling not exercised')
    return report


def reference_older_fluid(a,b,oldest,operator):
    """Independent dense projection of the original third layer; reuse map."""
    t,s=a.cells,b.cells
    v=oldest['physical'][a.global_ids,:7]
    fixed,match=ref._fixed(a,b);g=v[match]
    av=np.linalg.det(a.points[t[:,1:]]-a.points[t[:,:1]])/6
    bv=np.linalg.det(b.points[s[:,1:]]-b.points[s[:,:1]])/6
    M=np.zeros((len(b.points),len(b.points)));rhs=np.zeros((len(b.points),7))
    for c,V in zip(s,bv):M[np.ix_(c,c)]+=V*(np.ones((4,4))+np.eye(4))/20
    for i,j,C in zip(*(operator['fluid_'+k] for k in ('source_cell','target_cell','blocks'))):
        np.add.at(rhs,s[j],C@v[t[i]])
    D=M.sum(1);free=np.setdiff1d(np.arange(len(b.points)),fixed)
    K=np.block([[M[np.ix_(free,free)],D[free,None]],[D[None,free],np.zeros((1,1))]])
    R=np.vstack((rhs[free]-M[np.ix_(free,fixed)]@g,
                 (av@v[t].mean(1))[None,:]-D[fixed][None,:]@g))
    result=np.zeros_like(rhs);result[fixed]=g;result[free]=np.linalg.solve(K,R)[:-1]
    return result


def audit(root):
    hist,joint_report,candidate,operator=joint.audit(root)
    if not joint_report['three_layer_current_momentum_verified'] or not joint_report['target_pressure_verified']:
        raise ValueError('joint history candidate is not verified')
    r=root/'nonnested';run=r/'source-run'
    old,new=_load(r/'source'),_load(r/'target')
    a,arows,aa,acount=layout(old);b,brows,ba,bcount=layout(new)
    controls,loads=case_controls(run/'case.json')
    native_source,states,dt=native_vectors(r/'source',run/'part-2',run/'partial-checkpoint',
                                           old,aa,[1,2,3])
    if dt!=hist['accepted_dts']:raise ValueError('source history clocks differ')
    continued={}
    for k in (1,2):
        d=r/f'target-{k}'
        if case_controls(d/'case.json')!=(controls,loads):raise ValueError('target physics controls differ')
        rec,_,_=native_vectors(r/'target',d/f'part-{k}',d/'continued-checkpoint',new,ba,[4,5])
        continued[str(k)]=rec
    with (run/'partial.csv').open(newline='') as f:csv_rows=list(csv.DictReader(f))
    source_reports={}
    for i,state in enumerate(states):
        rate,order=bdf_rate(state['physical'],state['previous_physical'],dt[i],
                             older=None if i==0 else states[i-1]['previous_physical'],
                             previous_dt=0. if i==0 else dt[i-1])
        q=residual(a,arows,state['physical'],rate,controls,loads)
        archived=float(csv_rows[i]['residual'])
        if q['pure_free_residual_before_max']>max(1e-12,10*archived) or order!=int(csv_rows[i]['time_order']):
            raise ValueError('independent accepted source free momentum audit failed')
        q['archived_full_residual']=archived
        source_reports[str(i+1)]=q
    target=history.load(r/'target-1/pipeline/reference/reference-state.npz')
    for i,k in enumerate(('points','cells','regions')):
        np.testing.assert_array_equal(target[k],new[i])
        np.testing.assert_array_equal(candidate[k],new[i])
    older=reference_older_fluid(a,b,states[0],operator)
    ids=b.global_ids
    rate,_=bdf_rate(target['physical'][ids,:7],target['previous_physical'][ids,:7],
                    dt[2],older=older,previous_dt=dt[1])
    reference_rate=np.zeros_like(target['physical']);reference_rate[ids,:7]=rate
    before=residual(b,brows,target['physical'],reference_rate,controls,loads)
    rate=np.zeros_like(candidate['physical'])
    rate[ids,:3]=candidate['endpoint_fluid_velocity_rate']
    rate[ids,4:7]=candidate['endpoint_mesh_velocity']
    after=residual(b,brows,candidate['physical'],rate,controls,loads)
    # The specific archived blockwise candidate is known to satisfy its
    # pressure equations but NOT the complete pure fluid momentum balance.
    if (after['pressure_row_max_abs']>joint_report['pressure']['residual_limit']
            or after['pure_free_residual_best_l2']<=1e-6
            or after['pure_free_residual_best_l2']>after['pure_free_residual_before_l2']*(1+1e-12)):
        raise ValueError('unexpected archived momentum feasibility diagnostic')
    return dict(format=1,source_run=SOURCE_RUN,artifact_id=ARTIFACT,
                archive_sha256=ARCHIVE_SHA256,solver_commit=SOLVER,
                source_row_counts=acount,target_row_counts=bcount,
                native_source=native_source,native_continued=continued,
                source_residuals=source_reports,target_reference=before,target_joint=after,
                natural_pressure_is_traction=True,all_fluid_pressure_rows_independent=True,
                native_reduced_layout_verified=True,
                target_complete_momentum_verified=False,physical_case_rerun=False,
                strict_current_continuation_verified=False,
                scope='pinned conforming fixed-cap natural pressure layout; pure fluid momentum only, not interface solid/ALE total residual')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    if history.digest(a.archive)!=ARCHIVE_SHA256:raise ValueError('pinned source archive differs')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.archive) as z:z.extractall(root)
        report=audit(root)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()
