"""Rebuild solid reference momentum from seven authentic native checkpoints."""
import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from eonmesh import fsi_reference_projection as ref
from eonmesh.native_state import generation, read
from eonmesh.partition import _load
from eonmesh.solid_dynamics import history_rows
from tests.solid_dynamics_oracle import quadrature_rows
from tests.solid_dynamics_tangent_oracle import audit_endpoint
from tests.solid_endpoint_repair_audit import audit_repair
from tests.verify_strict_current_archive import ARCHIVE_SHA256, SOURCE_RUN, ARTIFACT, SOLVER

NATIVE=dict(scheme='bdf2',rcr_count=0)
KEYS=('physical','previous_physical','solid_displacement','previous_displacement')


def peak(a):
    return float(np.max(np.abs(a)))


def controls(path):
    cfg=json.loads(path.read_text());f=cfg['fsi'];d=f['domains']
    if (cfg['time']['scheme']!='bdf2' or f['body']!='elastic' or f['material']!='neo_hookean'
            or d['solid_region']!=20 or d['fluid_region']!=10
            or d['solid_constraints']!=[dict(tag=k,components=[0,1,2]) for k in (11,12)]
            or d.get('wall_supports') or d.get('reference_projection')
            or d.get('rcr_outlet') or d.get('rcr_outlets')):
        raise ValueError('unsupported pinned solid configuration')
    return dict(young=f['young'],poisson=f['poisson'],density=f['solid_density'])


def read_snapshot(path,data):
    with np.load(path,allow_pickle=False) as f:
        for i,k in enumerate(('points','cells','regions')):
            np.testing.assert_array_equal(f[k],data[i])
        return {k:f[k] for k in KEYS}


def check_run(bundle,part,checkpoint,data,log,material,steps,rank_count,
              *, initial=None, initial_time=0., initial_dt=0., physics=None):
    domains=ref._domains(data)
    s,f=domains['solid'],domains['fluid']
    ids=s.global_ids;X=s.points;t=s.cells
    caps=np.unique(s.faces[np.isin(s.tags,(11,12))])
    shared=np.flatnonzero(np.isin(ids,f.global_ids))
    pure=np.setdiff1d(np.arange(len(X)),np.union1d(caps,shared))
    free_shared=np.setdiff1d(shared,caps)
    if (len(t),len(X),len(caps),len(shared),len(pure),len(free_shared))!=(288,96,48,32,32,16):
        raise ValueError('pinned solid layout differs')
    paths=sorted((generation(p)[1]['step'],p) for p in checkpoint.iterdir()
                 if p.name.startswith('generation_'))
    if [k for k,_ in paths]!=steps:
        raise ValueError('pinned solid accepted steps differ')
    with log.open(newline='') as stream:rows=list(csv.DictReader(stream))
    if [int(c['step']) for c in rows]!=steps:raise ValueError('solver CSV steps differ')
    prev=initial;previous_dt=initial_dt;previous_time=initial_time
    reports={}
    for (step,path),c in zip(paths,rows):
        actual,q,receipt=read(bundle,part,path,NATIVE)
        for a,b in zip(actual[:3],data[:3]):np.testing.assert_array_equal(a,b)
        dt=float(receipt['global_state']['time_metadata'][0]);time=receipt['checkpoint']['time']
        signature=receipt['global_state']['transfer_physics_signature']
        if physics is None:physics=signature
        if (signature!=physics or receipt['checkpoint']['step']!=step
                or receipt['checkpoint']['ranks']!=rank_count
                or dt!=float(c['accepted_dt']) or time!=float(c['time'])
                or time!=float(c['evaluation_time'])
                or not np.isclose(time-previous_time,dt,rtol=0,atol=1e-15)):
            raise ValueError('accepted solid native clock or physics differs')
        if prev is not None:
            for k,pk in (('physical','previous_physical'),('solid_displacement','previous_displacement')):
                np.testing.assert_array_equal(q[pk],prev[k])
        d=q['solid_displacement'][ids];v=q['physical'][ids,7:10]
        pd=q['previous_displacement'][ids];pv=q['previous_physical'][ids,7:10]
        od=None if prev is None else prev['previous_displacement'][ids]
        ov=None if prev is None else prev['previous_physical'][ids,7:10]
        z=history_rows(X,t,d,v,pd,pv,dt,older_displacement=od,older_velocity=ov,
                       previous_dt=previous_dt,**material)
        o=quadrature_rows(X,t,d,v,pd,pv,dt,older_d=od,older_v=ov,
                          previous_dt=previous_dt,**material)
        np.testing.assert_array_equal(d[caps],0.)
        np.testing.assert_array_equal(v[caps],0.)
        np.testing.assert_allclose(z['cell_J'],o['cell_J'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(z['cell_kinetic_energy'],o['cell_kinetic_energy'],rtol=1e-12,atol=1e-20)
        for k in ('internal','inertia','residual','displacement_rate','acceleration'):
            np.testing.assert_allclose(z[k],o[k],rtol=0,atol=1e-12)
        J_error=abs(float(z['cell_J'].min())-float(c['endpoint_min_solid_j']))
        limit=max(1e-12,10*float(c['residual']))
        if (z['time_order']!=int(c['time_order']) or peak(z['kinematic_residual'])>1e-12
                or J_error>1e-12 or max(peak(z['residual'][pure]),peak(o['residual'][pure]))>limit):
            raise ValueError('accepted pure solid residual or kinematics failed')
        tangent=audit_endpoint(X,t,d,v,pd,pv,dt,od=od,ov=ov,
                               previous_dt=previous_dt,caps=caps,**material)
        repair=audit_repair(X,t,d,v,pd,pv,dt,od=od,ov=ov,previous_dt=previous_dt,
                            pure=pure,material=material)
        reports[str(step)]=dict(time=time,dt=dt,time_order=z['time_order'],
            manufactured_endpoint_repair=repair,
            endpoint_tangent=tangent,
            checkpoint_manifest_sha256=receipt['checkpoint']['manifest_sha256'],
            pure_free_max_abs=peak(z['residual'][pure]),
            oracle_pure_free_max_abs=peak(o['residual'][pure]),
            oracle_full_max_abs_difference=peak(z['residual']-o['residual']),
            kinematic_max_abs=peak(z['kinematic_residual']),
            min_J=float(z['cell_J'].min()),min_J_csv_error=J_error,
            max_shared_solid_contribution=peak(z['residual'][free_shared]),
            internal_max_abs=peak(z['internal']),inertia_max_abs=peak(z['inertia']),
            kinetic_energy=float(z['cell_kinetic_energy'].sum()),pure_free_limit=limit,
            shared_total_residual_verified=False)
        prev=q;previous_dt=dt;previous_time=time
    return reports,prev,previous_time,previous_dt,physics


def audit(root):
    if (root/'eonsim-commit.txt').read_text().strip()!=SOLVER:
        raise ValueError('pinned solver commit differs')
    r=root/'nonnested';run=r/'source-run';source=r/'source';target=r/'target'
    old,new=_load(source),_load(target)
    material=controls(run/'case.json')
    src,final,time,dt,physics=check_run(source,run/'part-2',run/'partial-checkpoint',
                              old,run/'partial.csv',material,[1,2,3],2)
    pipeline=r/'target-1/pipeline'
    original=read_snapshot(pipeline/'source-neutral/reference-state.npz',old)
    for k in KEYS:np.testing.assert_array_equal(original[k],final[k])
    first=pipeline/'reference/reference-state.npz'
    initial=read_snapshot(first,new)
    if first.read_bytes()!=(r/'target-2/pipeline/reference/reference-state.npz').read_bytes():
        raise ValueError('archived reference snapshots differ by rank')
    results={'source':src}
    for rank in (1,2):
        p=r/f'target-{rank}'
        if controls(p/'case.json')!=material:raise ValueError('target solid material differs')
        report,_,_,_,_=check_run(target,p/f'part-{rank}',p/'continued-checkpoint',new,
            p/'continued_restart3.csv',material,[4,5],rank,
            initial=initial,initial_time=time,initial_dt=dt,physics=physics)
        results[f'target-{rank}']=report
    return dict(format=1,source_run=SOURCE_RUN,artifact_id=ARTIFACT,
                archive_sha256=ARCHIVE_SHA256,solver_commit=SOLVER,
                material=material,law='neo_hookean',cases=results,
                solid_cells=288,solid_nodes=96,fixed_cap_nodes=48,pure_free_nodes=32,
                free_shared_nodes=16,accepted_pure_solid_rows_verified=True,
                accepted_endpoint_solid_tangent_verified=True,
                manufactured_pure_solid_endpoint_repair_verified=True,
                native_restart_compatible=False,shared_total_residual_verified=False,
                physical_case_rerun=False,strict_current_continuation_verified=False,
                scope='accepted source and reference-continued checkpoints; no target candidate correction or shared ALE balance')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    if hashlib.sha256(a.archive.read_bytes()).hexdigest()!=ARCHIVE_SHA256:
        raise ValueError('pinned original archive differs')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.archive) as z:z.extractall(root)
        report=audit(root)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()
