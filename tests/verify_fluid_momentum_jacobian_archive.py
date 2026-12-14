"""Pinned source and dual-measure target fluid Jacobian evidence."""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from eonmesh.native_state import generation, read
from eonmesh.partition import _load
from eonmesh.bdf2_history import validate_chain
from tests import verify_joint_history_archive as joint
from tests import verify_bdf2_target_history_archive as history
from tests.verify_reduced_pressure_archive import layout,case_controls
from tests.momentum_archive_tangent import check_tangent
from tests.verify_strict_current_archive import ARCHIVE_SHA256,SOURCE_RUN,ARTIFACT,SOLVER


def audit(root):
    hist,report,candidate,_=joint.audit(root,dual=True)
    if (not report.get('three_layer_reference_momentum_verified')
            or not report.get('three_layer_current_momentum_verified')
            or not report.get('target_pressure_verified')):
        raise ValueError('authenticated dual-measure target history required')
    r=root/'nonnested';run=r/'source-run';checkpoint=run/'partial-checkpoint'
    controls,loads=case_controls(run/'case.json')
    old,new=_load(r/'source'),_load(r/'target')
    a,_,_,_=layout(old);b,_,_,_=layout(new)
    paths=sorted((generation(p)[1]['step'],p) for p in checkpoint.iterdir()
                 if p.name.startswith('generation_'))
    if [k for k,_ in paths]!=[1,2,3]:raise ValueError('missing accepted source histories')
    states=[];dt=[];times=[]
    for i,(step,path) in enumerate(paths):
        data,q,rec=read(r/'source',run/'part-2',path,dict(scheme='bdf2',rcr_count=0))
        for x,y in zip(data[:3],old[:3]):np.testing.assert_array_equal(x,y)
        if (rec['checkpoint']['step']!=step
                or rec['checkpoint']['manifest_sha256']!=hist['checkpoint_manifests'][i]):
            raise ValueError('source checkpoint identity differs')
        states.append(q);dt.append(float(rec['global_state']['time_metadata'][0]))
        times.append(float(rec['checkpoint']['time']))
    if dt!=hist['accepted_dts'] or times!=hist['accepted_times']:
        raise ValueError('accepted history clocks differ')
    validate_chain(states,[1,2,3],times,dt)
    results={}
    for i,q in enumerate(states):
        ids=a.global_ids
        results['source-'+str(i+1)]=check_tangent(a.points,a.cells,
            q['physical'][ids,:7],q['previous_physical'][ids,:7],
            None if i==0 else states[i-1]['previous_physical'][ids,:7],
            a.faces,a.tags,loads,dt=dt[i],previous_dt=0. if i==0 else dt[i-1],
            seed=58310+i,**controls)
    for i,k in enumerate(('points','cells','regions')):
        np.testing.assert_array_equal(candidate[k],new[i])
    ids=b.global_ids
    results['target-dual']=check_tangent(b.points,b.cells,
        candidate['physical'][ids,:7],candidate['previous_physical'][ids,:7],
        candidate['older_physical'][ids,:7],b.faces,b.tags,loads,
        dt=dt[2],previous_dt=dt[1],seed=58319,**controls)
    return dict(format=1,source_run=SOURCE_RUN,artifact_id=ARTIFACT,
                archive_sha256=ARCHIVE_SHA256,solver_commit=SOLVER,
                checkpoint_manifests=hist['checkpoint_manifests'],cases=results,
                fluid_physical_tangent_verified=True,physical_case_rerun=False,
                native_restart_compatible=False,strict_current_continuation_verified=False,
                scope='fixed-tau affine fluid momentum and pressure tangent only; no shared solid/ALE rows')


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
