"""Reconstruct only the missing BDF2 target reference layer from pinned evidence."""
import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from eonmesh import bdf2_history as hist, fsi_reference_projection as ref
from eonmesh.native_state import generation, read
from eonmesh.partition import _load
from tests.verify_strict_current_archive import ARCHIVE_SHA256, SOURCE_RUN, ARTIFACT, SOLVER

KEYS=('physical','solid_displacement','previous_physical','previous_displacement')
FILES={
    'source-neutral/reference-state.npz':'193383103a5fccaf9e488321f1c3c52b53f8e87632abfc081bfbf0520974ccf8',
    'reference/reference-state.npz':'b6f9402aa4e034979550451301ac174c79b1f8474c93c23f65e7741272a53a2e',
    'reference/cross-mass.npz':'17c12c7e1778071495a894d79b16407efd6de0ff59144f55b9c49466925180a1',
    'reference/state.json':'3abf047e0b6c2fb571efa4fbca8bdaefa45f0695e8ffe4140e19d4f846a1dd71',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def peak(a):
    return float(np.max(np.abs(a)))


def dense_oracle(old,new,source,older,used):
    """Independently assemble dense reference mass, cross RHS and mean KKT."""
    result={}
    left,right=ref._domains(old),ref._domains(new)
    for name,a in left.items():
        b=right[name]
        fixed,match=ref._fixed(a,b)
        slots=ref._active('backward_euler',name)
        v=np.column_stack([source[k][a.global_ids,slot] for k,slot in slots])
        out=np.column_stack([older[k][b.global_ids,slot] for k,slot in slots])
        g=v[match]
        t,s=a.cells,b.cells
        av,bv=[np.linalg.det(d.points[c[:,1:]]-d.points[c[:,:1]])/6
               for d,c in ((a,t),(b,s))]
        M=np.zeros((len(b.points),len(b.points)))
        rhs=np.zeros_like(out)
        for c,V in zip(s,bv):
            M[np.ix_(c,c)]+=V*(np.ones((4,4))+np.eye(4))/20
        for i,j,C in zip(*(used[name+'_'+k] for k in ('source_cell','target_cell','blocks'))):
            np.add.at(rhs,s[j],C@v[t[i]])
        lump=M.sum(axis=1)
        total=float(bv.sum())
        required=av@v[t].mean(axis=1)
        absolute=av@np.abs(v[t]).mean(axis=1)
        M/=total;rhs/=total;D=lump/total
        free=np.setdiff1d(np.arange(len(b.points)),fixed)
        K=np.block([[M[np.ix_(free,free)],D[free,None]],
                    [D[None,free],np.zeros((1,1))]])
        R=np.vstack((rhs[free]-M[np.ix_(free,fixed)]@g,
                     required[None,:]/total-D[fixed][None,:]@g))
        oracle=np.linalg.solve(K,R)
        np.testing.assert_array_equal(out[fixed],g)
        np.testing.assert_allclose(out[free],oracle[:-1],rtol=2e-9,atol=2e-12*peak(v))
        residual=M@out-rhs+D[:,None]*oracle[-1]
        scale=np.max(np.abs(M@out)+np.abs(rhs)+np.abs(D[:,None]*oracle[-1]),axis=0)
        stationarity=peak(np.max(np.abs(residual[free]),axis=0)/np.maximum(scale,np.finfo(float).tiny))
        conservation=peak(np.abs(lump@out-required)/np.maximum(absolute,np.finfo(float).tiny))
        if conservation>2e-9+1e-12 or stationarity>5e-10:
            raise ValueError('independent history projection audit failed')
        result[name]=dict(reference_integral_relative_error=conservation,
                          stationarity_relative_error=stationarity,
                          max_dense_difference=peak(out[free]-oracle[:-1]),
                          fixed_nodes=len(fixed),fixed_trace_max_abs_error=peak(out[fixed]-g))
    return result


def audit(root):
    if (root/'eonsim-commit.txt').read_text().strip()!=SOLVER:
        raise ValueError('pinned solver differs')
    r=root/'nonnested'
    run=r/'source-run'
    checkpoint=run/'partial-checkpoint'
    native=dict(scheme='bdf2',rcr_count=0)
    pipe=r/'target-1'/'pipeline'
    other=r/'target-2'/'pipeline'
    for name,expected in FILES.items():
        if digest(pipe/name)!=expected or digest(other/name)!=expected:
            raise ValueError('pinned history artifact differs: '+name)
    source=load(pipe/'source-neutral/reference-state.npz')
    target=load(pipe/'reference/reference-state.npz')
    evidence=load(pipe/'reference/cross-mass.npz')
    receipt=json.loads((pipe/'reference/state.json').read_text())
    if (receipt['state_sha256']!=FILES['reference/reference-state.npz']
            or receipt['cross_mass_sha256']!=FILES['reference/cross-mass.npz']
            or receipt['source_neutral_state_sha256']!=FILES['source-neutral/reference-state.npz']
            or receipt['native_restart_compatible'] is not False):
        raise ValueError('reference receipt identity differs')
    current,clock=generation(checkpoint)
    paths=sorted((generation(p)[1]['step'],p) for p in checkpoint.iterdir()
                 if p.name.startswith('generation_'))
    if [n for n,_ in paths]!=[1,2,3] or paths[-1][1]!=current or clock['step']!=3:
        raise ValueError('missing actual older accepted state')
    with (run/'partial.csv').open(newline='') as stream:
        csv_rows=list(csv.DictReader(stream))
    if [int(q['step']) for q in csv_rows]!=[1,2,3]:
        raise ValueError('solver CSV steps differ')
    states,rec,dts,times=[],[],[],[]
    old=None
    for (step,path),q in zip(paths,csv_rows):
        data,fields,record=read(r/'source',run/'part-2',
                                checkpoint if step==3 else path,native)
        if any(not np.array_equal(data[i],source[k]) for i,k in enumerate(('points','cells','regions'))):
            raise ValueError('native source mesh differs from archive')
        dt=float(record['global_state']['time_metadata'][0])
        time=record['checkpoint']['time']
        if (record['checkpoint']['step']!=step or record['checkpoint']['ranks']!=2
                or dt!=float(q['accepted_dt']) or time!=float(q['time'])
                or time!=float(q['evaluation_time']) or int(q['time_order'])!=(1 if step==1 else 2)):
            raise ValueError('accepted native clock differs from solver CSV')
        if rec and record['global_state']['transfer_physics_signature']!=rec[-1]['global_state']['transfer_physics_signature']:
            raise ValueError('accepted physics identity differs')
        old=data;states.append(fields);rec.append(record);times.append(time);dts.append(dt)
    if rec[-1]!=receipt['source']:
        raise ValueError('accepted endpoint receipt differs')
    for k in KEYS:
        np.testing.assert_array_equal(states[-1][k],source[k])
    oldest=hist.validate_chain(states,[1,2,3],times,dts)
    new=_load(r/'target')
    for i,k in enumerate(('points','cells','regions')):
        np.testing.assert_array_equal(new[i],target[k])
    projected={k:target[k] for k in KEYS}
    ref._validated_fields(new,projected,'bdf2',1e-10)
    saved={k:v.copy() for k,v in projected.items()}
    # Archive hashes and native history were checked above. Permit a new
    # operator only for material blocks incompatible with today's kernel.
    older,used,report=hist.project_older(old,new,oldest,evidence,rebuild_if_changed=True)
    report['independent_dense']=dense_oracle(old,new,oldest,older,used)
    for k in KEYS:
        np.testing.assert_array_equal(projected[k],saved[k])
    a,b=ref._domains(old)['fluid'],ref._domains(new)['fluid']
    fixed,match=ref._fixed(a,b)
    i,j=a.global_ids[match],b.global_ids[fixed]
    for k in ('physical','previous_physical'):
        np.testing.assert_array_equal(source[k][i,:7],target[k][j,:7])
    np.testing.assert_array_equal(oldest['physical'][i,:7],older['physical'][j,:7])
    rate=hist.endpoint_rate(projected,older,dts[2],dts[1])
    source_rate=hist.endpoint_rate(states[-1],oldest,dts[2],dts[1])
    np.testing.assert_array_equal(rate[j,:3],source_rate[i,:3])
    np.testing.assert_array_equal(rate[j,4:7],source_rate[i,4:7])
    report.update(accepted_steps=[1,2,3],accepted_times=times,accepted_dts=dts,
                  source_run=SOURCE_RUN,artifact_id=ARTIFACT,archive_sha256=ARCHIVE_SHA256,
                  solver_commit=SOLVER,archive_files=FILES,
                  checkpoint_manifests=[x['checkpoint']['manifest_sha256'] for x in rec],
                  endpoint_velocity_rate_max_abs=peak(rate[b.global_ids,:3]),
                  endpoint_ale_velocity_max_abs=peak(rate[b.global_ids,4:7]),
                  fluid_trace_rate_max_abs_error=0.,accepted_target_layers_unchanged=True,
                  reference_third_history_verified=True,native_restart_compatible=False,
                  pressure_corrected=False,physical_case_rerun=False,strict_current_continuation_verified=False,
                  scope='reference history sidecar, not current momentum correction or solver restart')
    sidecar=dict(format=np.array(1),points=new[0],cells=new[1],regions=new[2],
                 older_physical=older['physical'],older_displacement=older['solid_displacement'],
                 fluid_node_ids=b.global_ids,endpoint_fluid_velocity_rate=rate[b.global_ids,:3],
                 endpoint_mesh_velocity=rate[b.global_ids,4:7])
    return report,sidecar,used


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    if digest(a.archive)!=ARCHIVE_SHA256:
        raise ValueError('pinned source archive differs')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.archive) as z:z.extractall(root)
        report,sidecar,used=audit(root)
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/'older-reference.npz',**sidecar)
    np.savez_compressed(a.out/'older-cross-mass.npz',**used)
    report['output_sha256']={p.name:digest(p) for p in a.out.iterdir()}
    with (a.out/'history.json').open('x') as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()
