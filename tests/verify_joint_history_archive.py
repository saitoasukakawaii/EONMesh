"""Authentic three-layer current momentum and endpoint pressure archive audit."""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path
import numpy as np

from eonmesh import fsi_reference_projection as ref
from eonmesh.bdf2_history import endpoint_rate
from eonmesh.native_state import generation, read
from eonmesh.partition import _load
from eonmesh.target_history_projection import project_three_layers
from tests import verify_bdf2_target_history_archive as history
from tests.verify_target_pressure_archive import dense_oracle
from tests.verify_strict_current_archive import ARCHIVE_SHA256, SOURCE_RUN, ARTIFACT, SOLVER


def peak(a):
    return float(np.max(np.abs(a)))


def integrals(domain, layer):
    q = layer[domain.global_ids]
    x = domain.points+q[:,4:7]
    t = domain.cells
    V = np.linalg.det(x[t[:,1:]]-x[t[:,:1]])/6
    if not np.isfinite(V).all() or np.any(V<=0):
        raise ValueError('invalid current source or target geometry')
    return x,V,V@q[t,:3].mean(axis=1),V@np.abs(q[t,:3]).mean(axis=1)


def velocity_oracle(domain,base,out,required,fixed,scale):
    x,V,_,_=integrals(domain,base)
    t=domain.cells
    u,v=base[domain.global_ids,:3],out[domain.global_ids,:3]
    M=np.zeros((len(x),len(x)))
    for c,vol in zip(t,V):M[np.ix_(c,c)]+=vol*(np.ones((4,4))+np.eye(4))/20
    D=M.sum(axis=1);free=np.setdiff1d(np.arange(len(x)),fixed)
    if len(free)!=18:raise ValueError('unexpected archived free fluid nodes')
    K=np.block([[M[np.ix_(free,free)],D[free,None]],[D[None,free],np.zeros((1,1))]])
    h=required-V@u[t].mean(axis=1)
    q=np.linalg.solve(K,np.vstack((np.zeros((len(free),3)),h)))
    np.testing.assert_array_equal(u[fixed],v[fixed])
    np.testing.assert_allclose(v[free],u[free]+q[:-1],rtol=0,atol=2e-12*max(peak(u),1e-12))
    err=np.abs(V@v[t].mean(axis=1)-required)
    if np.any(err>5e-10*scale+64*np.finfo(float).eps*float(scale.max())):
        raise ValueError('independent current momentum constraint failed')
    vr=np.linalg.det(domain.points[t[:,1:]]-domain.points[t[:,:1]])/6
    return dict(dense_difference=peak(v[free]-u[free]-q[:-1]),
                signed_current_integral_error=err.tolist(),
                signed_reference_integral_change=(vr@(v-u)[t].mean(axis=1)).tolist())


def dual_velocity_oracle(domain,base,out,required,fixed,scale):
    """Independent dense KKT using Gram-Schmidt instead of production SVD."""
    x,V1,_,_=integrals(domain,base)
    t=domain.cells;X=domain.points
    V0=np.linalg.det(X[t[:,1:]]-X[t[:,:1]])/6
    u,v=base[domain.global_ids,:3],out[domain.global_ids,:3]
    M=np.zeros((len(x),len(x)));R=np.zeros_like(M)
    for c,w,z in zip(t,V1,V0):
        M[np.ix_(c,c)]+=w*(np.ones((4,4))+np.eye(4))/20
        R[np.ix_(c,c)]+=z*(np.ones((4,4))+np.eye(4))/20
    C=np.stack((R.sum(1),M.sum(1)))
    free=np.setdiff1d(np.arange(len(x)),fixed)
    if len(free)!=18:raise ValueError('unexpected archived free fluid nodes')
    B=C[:,free];rhs=required-C@u
    n0=float(np.linalg.norm(B[0]));a0=B[0]/n0
    alpha=float(B[1]@a0);b1=B[1]-alpha*a0;n1=float(np.linalg.norm(b1))
    if not np.isfinite(n1) or n1<=64*np.finfo(float).eps*n0:
        raise ValueError('pinned dual rows unexpectedly rank deficient')
    B2=np.stack((a0,b1/n1))
    h2=np.stack((rhs[0]/n0,(rhs[1]-alpha*rhs[0]/n0)/n1))
    K=np.block([[M[np.ix_(free,free)],B2.T],[B2,np.zeros((2,2))]])
    sol=np.linalg.solve(K,np.vstack((np.zeros((len(free),3)),h2)))
    np.testing.assert_array_equal(u[fixed],v[fixed])
    # Independent subtraction/assembly of the near-dependent RHS has
    # amplified roundoff. This is a comparison gate, not a conservation
    # relaxation: check both original physical integrals separately.
    np.testing.assert_allclose(v[free]-u[free],sol[:-2],rtol=0,
                               atol=2e-10*max(peak(u),1e-12))
    err=np.abs(np.stack((V0,V1))@v[t].mean(1)-required)
    limit=5e-10*scale+64*np.finfo(float).eps*scale.max(axis=1)[:,None]
    if np.any(err>limit):raise ValueError('independent dual momentum constraint failed')
    return dict(dense_difference=peak(v[free]-u[free]-sol[:-2]),
                signed_integral_errors=err.tolist(),gram_schmidt_second_row_norm=n1)


def audit(root, *, dual=False):
    hist,sidecar,operator=history.audit(root)
    if not hist['reference_third_history_verified'] or not hist['accepted_target_layers_unchanged']:
        raise ValueError('three-layer authenticated history required')
    r=root/'nonnested';run=r/'source-run';pipe=r/'target-1/pipeline'
    source=history.load(pipe/'source-neutral/reference-state.npz')
    target=history.load(pipe/'reference/reference-state.npz')
    paths=sorted((generation(p)[1]['step'],p) for p in (run/'partial-checkpoint').iterdir()
                 if p.name.startswith('generation_'))
    if [s for s,_ in paths]!=[1,2,3]:raise ValueError('missing accepted histories')
    old_data,old_source,receipt=read(r/'source',run/'part-2',paths[0][1],dict(scheme='bdf2',rcr_count=0))
    if receipt['checkpoint']['manifest_sha256']!=hist['checkpoint_manifests'][0]:
        raise ValueError('oldest native state identity differs')
    for i,k in enumerate(('points','cells','regions')):
        np.testing.assert_array_equal(old_data[i],source[k])
        np.testing.assert_array_equal(target[k],sidecar[k])
    new_data=_load(r/'target')
    for i,k in enumerate(('points','cells','regions')):np.testing.assert_array_equal(new_data[i],target[k])
    a,b=ref._domains(old_data)['fluid'],ref._domains(new_data)['fluid']
    fixed,match=ref._fixed(a,b)
    if len(fixed)!=50 or len(a.cells)!=216 or len(b.cells)!=216 or len(b.points)!=68:
        raise ValueError('unexpected archive mesh dimensions')
    state={k:target[k] for k in history.KEYS}
    older=dict(physical=sidecar['older_physical'],solid_displacement=sidecar['older_displacement'])
    source_layers=(source['physical'],source['previous_physical'],old_source['physical'])
    base_layers=(state['physical'],state['previous_physical'],older['physical'])
    req=[];scales=[];ref_req=[];ref_scales=[]
    vr=np.linalg.det(a.points[a.cells[:,1:]]-a.points[a.cells[:,:1]])/6
    for q,v in zip(source_layers,base_layers):
        np.testing.assert_array_equal(q[a.global_ids[match],:7],v[b.global_ids[fixed],:7])
        _,_,m,s=integrals(a,q);req.append(m);scales.append(s)
        if dual:
            u=q[a.global_ids,:3]
            ref_req.append(vr@u[a.cells].mean(1));ref_scales.append(vr@np.abs(u[a.cells]).mean(1))
    fsi=json.loads((run/'case.json').read_text())['fsi']
    if (fsi['body']!='elastic' or fsi.get('stabilization_model','volume')!='volume'
            or 'stabilization_tau' not in fsi or fsi.get('stabilization_time_scale') is not None
            or any(k in fsi['domains'] for k in ('rcr_outlet','rcr_outlets'))):
        raise ValueError('requires pinned fixed-tau conforming FSI')
    controls=dict(density=fsi['density'],tau=fsi['stabilization_tau'])
    if dual:controls.update(reference_required=ref_req,reference_absolute_scale=ref_scales)
    saved_state={k:v.copy() for k,v in state.items()}
    saved_older={k:v.copy() for k,v in older.items()}
    dt=hist['accepted_dts']
    corrected,corrected_old,rate,report=project_three_layers(
        target['points'],target['cells'],target['regions'],state,older,req,scales,dt[2],dt[1],**controls)
    for original,saved in ((state,saved_state),(older,saved_older)):
        for k in saved:np.testing.assert_array_equal(original[k],saved[k])
    for k in ('solid_displacement','previous_displacement'):np.testing.assert_array_equal(corrected[k],state[k])
    np.testing.assert_array_equal(corrected_old['solid_displacement'],older['solid_displacement'])
    layers=(corrected['physical'],corrected['previous_physical'],corrected_old['physical'])
    for k,(label,base,out,required,scale) in enumerate(zip(('endpoint','previous','older'),base_layers,layers,req,scales)):
        mask=np.ones(base.shape,dtype=bool);mask[b.global_ids,:3]=False
        if k==0:mask[b.global_ids,3]=False
        np.testing.assert_array_equal(out[mask],base[mask])
        if dual:
            if report['momentum'][label]['rank']!=2:raise ValueError('pinned dual rank differs')
            report['momentum'][label]['independent']=dual_velocity_oracle(
                b,base,out,np.stack((ref_req[k],required)),fixed,np.stack((ref_scales[k],scale)))
        else:
            report['momentum'][label]['independent']=velocity_oracle(b,base,out,required,fixed,scale)
    sr=endpoint_rate({k:source[k] for k in history.KEYS},old_source,dt[2],dt[1])
    np.testing.assert_array_equal(rate[b.global_ids[fixed],:3],sr[a.global_ids[match],:3])
    np.testing.assert_array_equal(rate[b.global_ids[fixed],4:7],sr[a.global_ids[match],4:7])
    x,_,_,_=integrals(b,corrected['physical'])
    q=corrected['physical'][b.global_ids];p0=state['physical'][b.global_ids,3]
    pressure_controls=dict(density=fsi['density'],tau=fsi['stabilization_tau'])
    p,A,f,w=dense_oracle(x,b.cells,q[:,:3],p0,rate[b.global_ids,:3],rate[b.global_ids,4:7],**pressure_controls)
    np.testing.assert_allclose(q[:,3],p,rtol=0,atol=2e-10*max(peak(p),peak(p0)))
    full=peak(A@q[:,3]+f)
    if full>report['pressure']['residual_limit']:raise ValueError('independent pressure residual failed')
    report['pressure'].update(independent_dense_difference=peak(p-q[:,3]),independent_full_residual=full)
    report.update(three_layer_current_momentum_verified=True,target_pressure_verified=True,
                  boundary_rate_error=0.,native_restart_compatible=False,physical_case_rerun=False,
                  strict_current_continuation_verified=False,prescribed_pressure_trace_enforced=False,
                  scope='blockwise feasibility with current momentum, not a global joint minimizer or full FSI')
    if dual:
        # MESH-58F2D: record the actual unresolved pure-fluid momentum
        # rows; never infer full balance from two integral equalities.
        from tests.verify_reduced_pressure_archive import layout,case_controls,residual
        domain,rows,_,_=layout(new_data)
        c,loads=case_controls(run/'case.json')
        report['pure_fluid_momentum_diagnostic']=residual(
            domain,rows,corrected['physical'],rate,c,loads)
        report.update(three_layer_reference_momentum_verified=True,
                      target_complete_momentum_verified=False,
                      scope='blockwise dual-measure momentum and pressure feasibility, not full FSI residual')
    candidate=dict(format=np.array(1),points=target['points'],cells=target['cells'],regions=target['regions'],
                   physical=corrected['physical'],previous_physical=corrected['previous_physical'],
                   older_physical=corrected_old['physical'],solid_displacement=corrected['solid_displacement'],
                   previous_displacement=corrected['previous_displacement'],older_displacement=corrected_old['solid_displacement'],
                   endpoint_fluid_velocity_rate=rate[b.global_ids,:3],endpoint_mesh_velocity=rate[b.global_ids,4:7],
                   fluid_node_ids=b.global_ids)
    return hist,report,candidate,operator


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--dual',action='store_true',help='also enforce reference momentum at every history layer')
    a=p.parse_args()
    if history.digest(a.archive)!=ARCHIVE_SHA256:raise ValueError('pinned source archive differs')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.archive) as z:z.extractall(root)
        hist,report,candidate,operator=audit(root,dual=a.dual)
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/'joint-history.npz',**candidate)
    np.savez_compressed(a.out/'older-cross-mass.npz',**operator)
    record=dict(format=1,source_run=SOURCE_RUN,artifact_id=ARTIFACT,archive_sha256=ARCHIVE_SHA256,
                solver_commit=SOLVER,history=hist,joint_projection=report,
                output_sha256={p.name:history.digest(p) for p in a.out.iterdir()},
                native_restart_compatible=False,physical_case_rerun=False)
    with (a.out/'joint-history.json').open('x') as f:json.dump(record,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(record,allow_nan=False),flush=True)


if __name__=='__main__':main()
