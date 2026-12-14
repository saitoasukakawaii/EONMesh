"""Independent strict-current feasibility audit of a verified real FSI archive.

Reuse the accepted solver checkpoint and verified reference projection;
do not rerun the physical case or claim a strict-current continuation.
"""
import argparse
import hashlib
import itertools
import json
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ARCHIVE_SHA256="b568d609d60839b56309a8107aa0558fc15fdab6ae74f2e043996f82497aad94"
SOURCE_RUN=49212239065
ARTIFACT=16716964797
SOLVER="1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4"
TOL=1e-9


def geometry(data,fields,key):
    """Assemble the fluid constraint matrix from tetrahedral shape gradients."""
    points,cells,regions=data[:3]
    t=cells[regions==10]
    ids=np.unique(t)
    local=np.full(len(points),-1,dtype=np.int64);local[ids]=np.arange(len(ids))
    t=local[t];X=points[ids]
    x=X+fields[key][ids,4:7];u=fields[key][ids,:3]
    edges=x[t[:,1:]]-x[t[:,:1]]
    volume=np.linalg.det(edges)/6
    assert np.isfinite(volume).all() and np.all(volume>0)
    # Independent direct affine gradient assembly, not production _divergence.
    g=np.linalg.inv(edges).transpose(0,2,1)
    g=np.concatenate((-g.sum(axis=1,keepdims=True),g),axis=1)
    C=np.zeros((len(t),3*len(X)))
    cols=(3*t[:,:,None]+np.arange(3)).reshape(-1,12)
    C[np.arange(len(t))[:,None],cols]=g.reshape(-1,12)
    triangles=np.sort(t[:,list(itertools.combinations(range(4),3))].reshape(-1,3),axis=1)
    faces,counts=np.unique(triangles,axis=0,return_counts=True)
    assert np.all(counts<=2)
    trace=np.unique(faces[counts==1])
    weights=np.repeat(volume/4,4)
    lump=np.bincount(t.ravel(),weights=weights,minlength=len(X))
    assert np.all(lump>0)
    W=np.zeros((len(X),len(t)))
    np.add.at(W,(t.ravel(),np.repeat(np.arange(len(t)),4)),weights/lump[t.ravel()])
    return dict(X=X,x=x,t=t,u=u,volume=volume,C=C,W=W,trace=trace,lump=lump)


def minimax(F,b):
    """Numerical primal/dual check of min_z ||F z-b||_infinity.

    HiGHS dual residuals are checked explicitly. This is a floating-point
    numerical feasibility result, not an exact-arithmetic proof.
    """
    from scipy.optimize import linprog
    n=F.shape[1]
    minus_one=-np.ones((len(b),1))
    A=np.vstack((np.c_[F,minus_one],np.c_[-F,minus_one]))
    rhs=np.r_[b,-b]
    result=linprog(np.r_[np.zeros(n),1.],A_ub=A,b_ub=rhs,
                   bounds=[(None,None)]*n+[(0,None)],method="highs")
    if not result.success:raise RuntimeError("independent minimax solve failed: "+result.message)
    primal=float(np.max(np.abs(F@result.x[:-1]-b)))
    multipliers=np.asarray(result.ineqlin.marginals)
    dual=float(rhs@multipliers)
    dual_stationarity=float(np.max(np.abs(A[:,:n].T@multipliers))) if n else 0.
    dual_norm=float(np.sum(np.abs(multipliers)))
    assert np.isfinite([primal,dual,dual_stationarity,dual_norm]).all()
    assert np.max(multipliers)<=1e-9 and dual_norm<=1+1e-8
    assert dual_stationarity<1e-8 and abs(primal-dual)<1e-7
    assert abs(primal-result.fun)<1e-7
    return dict(minimax_residual=primal,dual_objective=dual,dual_stationarity=dual_stationarity,
                dual_l1_norm=dual_norm,primal_dual_gap=abs(primal-dual),
                free_dofs=n,constraint_rows=len(b))


def level_report(old,new,original,candidate,key,mode,preflight):
    a=geometry(old,original,key);b=geometry(new,candidate,key)
    scale=float(np.max(np.abs(a["u"]))) or 1.
    source_volume=math.fsum(a["volume"])
    target_volume=math.fsum(b["volume"])
    L=float(np.cbrt(target_volume))
    lookup={tuple(a["X"][i]):int(i) for i in a["trace"]}
    mapped=np.array([lookup[tuple(b["X"][i])] for i in b["trace"]])
    assert len(mapped)==len(lookup)
    np.testing.assert_array_equal(a["x"][mapped],b["x"][b["trace"]])
    np.testing.assert_array_equal(a["u"][mapped],b["u"][b["trace"]])
    fixed=np.zeros_like(b["u"]);fixed[b["trace"]]=a["u"][mapped]/scale
    free_nodes=np.setdiff1d(np.arange(len(b["X"])),b["trace"])
    free=(3*free_nodes[:,None]+np.arange(3)).ravel()
    source_div=a["C"]@a["u"].ravel()
    flux=math.fsum(a["volume"]*source_div)
    normalized=flux*float(np.cbrt(source_volume))/(scale*source_volume)
    np.testing.assert_allclose(normalized,preflight["normalized_signed_flux"],rtol=0,atol=1e-11)
    assert preflight["fixed_trace_compatible"]
    momentum=np.kron((b["lump"]/target_volume)[None,:],np.eye(3))
    # Match exact source integral divided by the target volume.
    required=(a["volume"]@a["u"][a["t"]].mean(axis=1))/(target_volume*scale)
    G=b["W"]@b["C"] if mode=="weak_p1" else b["C"]
    D=np.vstack((momentum,L*G));h=np.r_[required,np.zeros(len(G))]
    rec=minimax(D[:,free],h-D@fixed.ravel())
    rec.update(source_net_flux=flux,source_normalized_flux=normalized,
               source_max_normalized_cell_divergence=float(np.max(np.abs(source_div))*np.cbrt(source_volume)/scale),
               tolerance=TOL,zero_divergence_and_momentum_feasible=bool(rec["minimax_residual"]<=TOL))
    # The pinned real stabilized state is decisively incompatible with
    # the zero-divergence target; do not accept generic exceptions or
    # a tolerance-sized ambiguous LP result as proof.
    assert rec["dual_objective"]>100*TOL and not rec["zero_divergence_and_momentum_feasible"],rec
    return rec


def audit(root):
    from eonmesh import divergence_projection as dp
    from eonmesh import nonnested_restart as nr
    from eonmesh import fsi_kinematic_transfer as kin
    from eonmesh.native_state import read
    from eonmesh.partition import _load
    from eonmesh.config import load_json
    assert (root/"eonsim-commit.txt").read_text().strip()==SOLVER
    root=root/"nonnested";source=root/"source";target=root/"target"
    part=root/"source-run"/"part-2";checkpoint=root/"source-run"/"partial-checkpoint"
    tp=root/"target-1"/"part-1";archive=root/"target-1"/"pipeline"
    native={"scheme":"bdf2","rcr_count":0}
    summary=load_json(root/"summary.json")
    assert summary["physical_continuation_verified"] is True and summary["accepted_step_before"]==3
    # Reconstruct previously accepted reference evidence without solving it.
    nr.verify(source,target,part,checkpoint,tp,archive,{"native":native,"mode":"reference"})
    old,original,receipt=read(source,part,checkpoint,native)
    assert receipt["checkpoint"]["step"]==3 and receipt["checkpoint"]["ranks"]==2
    assert np.max(np.abs(original["physical"][:,:3]))>0
    new=_load(target)
    with np.load(archive/"reference"/"reference-state.npz",allow_pickle=False) as f:
        candidate={k:f[k] for k in original}
    modes={}
    for mode in ("weak_p1","cellwise_p0"):
        current={"fluid":{"divergence_mode":mode,"constraint_tolerance":TOL}}
        cfg={"native":native,"mode":"strict_current","current":current}
        gate=nr.preflight(source,part,checkpoint,cfg)
        levels={label:level_report(old,new,original,candidate,key,mode,gate["levels"][label])
                for label,key in (("endpoint","physical"),("previous","previous_physical"))}
        # Check the actual correction path rejects for its equality
        # constraints, not for unrelated I/O or an arbitrary exception.
        try:kin.project(old,new,original,candidate,"bdf2",current)
        except dp.ConstraintIncompatibilityError as exc:
            rejection=str(exc)
            witness=exc.report
            assert witness["stage"]=="before_current_overlap"
            assert witness["numerical_dual_objective"]>TOL
            assert witness["dual_stationarity"]<=witness["dual_stationarity_limit"]
            # The independent primal minimax optimum bounds every
            # normalized left-nullspace dual witness from above.
            assert witness["numerical_dual_objective"]<=levels["endpoint"]["minimax_residual"]+1e-7
        else:raise AssertionError("strict current correction accepted incompatible real histories")
        modes[mode]=dict(preflight=gate["levels"],independent=levels,
                         production_rejection=rejection,production_preflight=witness)
    assert read(source,part,checkpoint,native)[2]==receipt
    return dict(format=1,source_run=SOURCE_RUN,artifact_id=ARTIFACT,artifact_sha256=ARCHIVE_SHA256,
                solver_commit=SOLVER,source_checkpoint=receipt["checkpoint"],modes=modes,
                real_checkpoint_audited=True,strict_current_feasible=False,
                physical_continuation_verified=False,physical_case_rerun=False,
                scope="real stabilized BDF2 fixed-trace incompatibility on the archived nonnested target; no strict solver continuation")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    if hashlib.sha256(a.archive.read_bytes()).hexdigest()!=ARCHIVE_SHA256:
        raise ValueError("pinned solver evidence ZIP digest differs")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.archive) as z:z.extractall(root)
        report=audit(root)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as stream:json.dump(report,stream,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=="__main__":main()
