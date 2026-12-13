"""Actual solver-mediated continuation of an accepted state on a new Tet4 mesh.

All native signatures, reduced rows and subsequent checkpoints are created
by the candidate EONSim executable, never by Python. Compare independent
same-mesh native restart, neutral same-mesh import, new-mesh rank-count
consistency, and a native restart produced after the new-mesh import.
"""
import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from eonmesh.bundle import build,check,_hash,_write_json
from eonmesh.native_state import read,transfer,generation
from eonmesh.restart_bridge import pack
from eonmesh.state_conservation import integrals,compare
from eonmesh.transform import transform,verify
from eonmesh.fsi_estimate import indicators,settings as indicator_settings
from eonmesh.adaptive_accept import decision

PHYSICS={"fluid_density":1.,"solid_density":1.,"young":100.,"poisson":.3}
INDICATOR={"viscosity":1.,"young":100.,"poisson":.3,"traction_scale_pa":1.,
           "velocity_scale_m_s":.01,"length_scale_m":1.,"theta":.5}


def invoke(exe,mpi,root,label,args,ranks=1,fail=None):
    cmd=[str(exe),*map(str,args)]
    if ranks>1:cmd=[str(mpi),"-n",str(ranks),*cmd]
    proc=subprocess.run(cmd,capture_output=True,text=True,timeout=240)
    log=proc.stdout+proc.stderr
    (root/(label+".log")).write_text(log)
    if fail is not None:
        if proc.returncode==0 or fail not in log:raise RuntimeError("expected rejection: "+log[-6000:])
        return log
    if proc.returncode or log.count("status=success")!=1:
        raise RuntimeError(log[-8000:])
    return log


def configuration(mesh,scheme):
    cfg=json.loads((mesh/"eonsim.json").read_text())
    cfg["mesh"]=str(mesh/"fluid.msh")
    cfg["output"]="solution.vtu"  # Required by the native case parser, including -prepare.
    f=cfg["fsi"];f["domains"]["solid_mesh"]=str(mesh/"solid.msh")
    f.update(material="neo_hookean",density=1,viscosity=1,solid_density=1,young=100,
             poisson=.3,dt=.002,steps=5,pressure=0,output_interval=1,stabilization_tau=.05,
             inlet={"tag":1,"ramp_time":.006,"flow_rate":{"profile":"circle","axis":0,
                    "center":[0,0,0],"radius":1,"mean":.01,"amplitude":.005,"period":.04}})
    cfg["time"]={"scheme":scheme}
    cfg["solver"]={"relative_tolerance":1e-11,"absolute_tolerance":1e-13,"maximum_iterations":30}
    return cfg


def prep(exe,mpi,root,mesh,scheme,ranks):
    case=root/"case.json";cfg=configuration(mesh,scheme)
    _write_json(case,cfg)
    part=root/f"part-{ranks}"
    invoke(exe,mpi,root,f"prepare-{ranks}",["-case",case,"-prepare",part,"-parts",ranks])
    return case,part


def solve(exe,mpi,root,label,case,part,ranks,extra=(),fail=None):
    ck=root/(label+"-checkpoint")
    log=invoke(exe,mpi,root,label,["-case",case,"-partition",part,"-output",root/(label+".vtu"),
                      "-checkpoint",ck,"-fsi_transfer_export",*extra],ranks,fail)
    if fail is not None:
        assert not (ck/"current").exists()
        return ck,log
    return ck,log


def check_steps(log,want):
    seen=[int(x) for x in re.findall(r"^fsi_step=(\d+)\b",log,re.M)]
    if seen!=want:raise AssertionError(f"accepted steps {seen} differ from {want}")


def difference(x,y):
    assert x.keys()==y.keys()
    return max(float(np.max(np.abs(x[k]-y[k]))) for k in x)


def endpoint_indicator(data,fields):
    p,t,r,*_=data
    x=fields["physical"];d=fields["solid_displacement"]
    f={"velocity":x[:,:3],"pressure":x[:,3:4],"mesh_displacement":x[:,4:7]}
    s={"velocity":x[:,7:10],"displacement":d}
    result=indicators(p,t,r,f,s,INDICATOR)
    result.update(settings=indicator_settings(INDICATOR),estimator="exploratory-FSI-endpoint-reference-traction-jump")
    return result


def run_scheme(exe,mpi,mesh,root,scheme):
    root.mkdir()
    opts={"scheme":scheme,"rcr_count":0}
    case,part=prep(exe,mpi,root,mesh,scheme,2)
    checkpoint,log=solve(exe,mpi,root,"partial",case,part,2,["-stop_after",3])
    check_steps(log,[1,2,3])
    data,fields,initial=read(mesh,part,checkpoint,opts)
    assert initial["checkpoint"]["step"]==3
    assert "transfer_physics_signature" in initial["global_state"]
    before=integrals(*data[:3],fields["physical"],fields["solid_displacement"],**PHYSICS)
    native,log=solve(exe,mpi,root,"native-resume",case,part,2,["-restart",checkpoint])
    check_steps(log,[4,5])
    _,native_fields,native_receipt=read(mesh,part,native,opts)

    # Zero-operation nested transform exercises exactly the same mesh and
    # solver algebra without constructing a forged native checkpoint.
    p,t,r,a,tags,_=data
    face=a.neighbors>=0
    marked=np.unique(np.r_[a.owners[face],a.neighbors[face]])
    marks={"source_manifest_sha256":initial["source_manifest_sha256"],"marked_cell_ids":(marked+1).tolist()}
    same=root/"same"
    rec=transform(mesh,same,"refine",{"edge_policy":"interface","max_edges":1,
                  "min_quality":1.},marks)
    assert not rec["operations"] and verify(mesh,same)==rec
    same_neutral=root/"same-neutral"
    transfer(mesh,same,part,checkpoint,opts,same_neutral)
    same_import=root/"same-import"
    pack(same/"mesh",same_neutral,part,same_import)
    same_ck,log=solve(exe,mpi,root,"neutral-same",case,part,2,["-fsi_import_state",same_import])
    check_steps(log,[4,5])
    assert "fsi_transfer_import accepted_step=3" in log
    _,same_fields,_=read(mesh,part,same_ck,opts)
    same_error=difference(native_fields,same_fields)
    assert same_error<2e-8,same_error

    # Real new common-node interface: both sides of every selected edge
    # star share the new midpoint and exactly retain the old P1 functions.
    derived=root/"derived"
    rec=transform(mesh,derived,"refine",{"edge_policy":"interface","max_edges":20,"parts":2},marks)
    assert rec["operations"] and verify(mesh,derived)==rec
    target=derived/"mesh";neutral=root/"neutral"
    transfer(mesh,derived,part,checkpoint,opts,neutral)
    with np.load(neutral/"reference-state.npz",allow_pickle=False) as q:
        after=integrals(q["points"],q["cells"],q["regions"],q["physical"],q["solid_displacement"],**PHYSICS)
    conservation=compare(before,after)
    _write_json(root/"conservation.json",conservation)
    results={};end_fields={};end_receipts={}
    for ranks in (1,2):
        folder=root/f"new-{ranks}";folder.mkdir()
        target_case,target_part=prep(exe,mpi,folder,target,scheme,ranks)
        package=folder/"import"
        pack(target,neutral,target_part,package)
        ck,log=solve(exe,mpi,folder,"continued",target_case,target_part,ranks,["-fsi_import_state",package])
        assert "fsi_transfer_import accepted_step=3" in log
        check_steps(log,[4,5])
        target_data,end_fields[ranks],end_receipts[ranks]=read(target,target_part,ck,opts)
        results[str(ranks)]={"accepted_step":end_receipts[ranks]["checkpoint"]["step"],
                             "time":end_receipts[ranks]["checkpoint"]["time"],
                             "ghost_error":end_receipts[ranks]["max_ghost_absolute_error"]}
        # Produce an actual native checkpoint after the first new-mesh step,
        # then use the unmodified normal restart path for the next step.
        if ranks==2:
            step4,log=solve(exe,mpi,folder,"step4",target_case,target_part,ranks,
                            ["-fsi_import_state",package,"-stop_after",4])
            check_steps(log,[4])
            final,log=solve(exe,mpi,folder,"restart-new",target_case,target_part,ranks,["-restart",step4])
            check_steps(log,[5])
            _,again,_=read(target,target_part,final,opts)
            new_native_error=difference(end_fields[ranks],again)
            assert new_native_error<2e-8,new_native_error
            changed=configuration(target,scheme);changed["fsi"]["young"]=101.
            bad_case=folder/"changed.json";_write_json(bad_case,changed)
            solve(exe,mpi,folder,"wrong-physics",bad_case,target_part,ranks,
                  ["-fsi_import_state",package],fail="FSI transfer physics signature mismatch")
            bad=folder/"bad-identity";shutil.copytree(package,bad)
            with h5py.File(bad/"transfer_rank1.h5","r+") as f:f["coordinates"][0]+=.01
            solve(exe,mpi,folder,"wrong-identity",target_case,target_part,ranks,
                  ["-fsi_import_state",bad],fail="FSI transfer target coordinates mismatch")
            bad=folder/"bad-trace";shutil.copytree(package,bad)
            with h5py.File(bad/"transfer_rank0.h5","r+") as f:
                # A constrained inlet slot on this fixture is guaranteed by
                # the x=0 cap. Corrupt a velocity, not a native signature.
                xyz=f["coordinates"][:].reshape(-1,3)
                node=int(np.flatnonzero(xyz[:,0]==0)[0])
                f["physical"][node*10]+=1.
            solve(exe,mpi,folder,"wrong-constraint",target_case,target_part,ranks,
                  ["-fsi_import_state",bad],fail="FSI transfer violates prescribed/inactive slot")
    parallel_error=difference(end_fields[1],end_fields[2])
    assert parallel_error<2e-8,parallel_error
    baseline_indicator=endpoint_indicator(data,native_fields)
    candidate_indicator=endpoint_indicator(target_data,end_fields[2])
    gate=decision(baseline_indicator,candidate_indicator,len(t),check(target)["tetrahedra"],{})
    summary={"scheme":scheme,"source_cells":len(t),"target_cells":check(target)["tetrahedra"],
             "accepted_step_before":3,"accepted_step_after":5,"same_mesh_import_max_error":same_error,
             "new_mesh_native_restart_max_error":new_native_error,"new_mesh_1_vs_2_rank_max_error":parallel_error,
             "rank_results":results,"conservation":conservation,"candidate_gate":gate,
             "negative_physics_identity_constraint_rejected":True}
    _write_json(root/"summary.json",summary)
    print("cross_mesh_restart",json.dumps(summary,allow_nan=False),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable",type=Path);parser.add_argument("mpiexec",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    geom={"type":"tube","stations":[{"x":0,"radius":1,"thickness":.2},
              {"x":4,"radius":1,"thickness":.2}],"sectors":12,"radial_layers":3,
          "axial_size":.8,"wall_layers":2}
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":geom})
    mesh=root/"mesh";build(root/"recipe.json",mesh)
    rows=[]
    for scheme in ("generalized_alpha","bdf2"):
        rows.append(run_scheme(a.executable.resolve(),a.mpiexec.resolve(),mesh,root/scheme,scheme))
        _write_json(root/"summary.json",{"schemes":rows})
    print("Actual new-mesh continuation and ordinary native restart passed.",flush=True)


if __name__=="__main__":main()
