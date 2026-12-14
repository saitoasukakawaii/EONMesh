"""Actual RCR-coupled neutral import, same mesh and refined mesh controls.

No synthetic port initialization: preserve accepted global histories and
endpoint reduced pressure; independently evaluate circuit equations from CSV.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path
import h5py
import numpy as np
from eonmesh.bundle import build,_write_json,_hash
from eonmesh.partition import _load
from eonmesh.native_state import read,transfer,generation
from eonmesh.restart_bridge import pack
from eonmesh.transform import transform,verify
from eonmesh.state_conservation import integrals,compare
from verify_restart_bridge import configuration,invoke,check_steps,difference,PHYSICS

MODEL={"tag":2,"proximal_resistance":2.,"distal_resistance":4.,"compliance":.5,
       "distal_pressure":.01,"initial_capacitor_pressure":.03}
GLOBALS=("rcr_capacitor","transfer_rcr_ports")


def setup(root,mesh,scheme,ranks,exe,mpi):
    root.mkdir()
    case=configuration(mesh,scheme)
    case["fsi"]["steps"]=6
    case["fsi"]["domains"]["rcr_outlet"]=MODEL
    if scheme=="generalized_alpha":case["time"]["rho_infinity"]=.5
    path=root/"case.json";_write_json(path,case)
    part=root/"part"
    invoke(exe,mpi,root,"prepare",["-case",path,"-prepare",part,"-parts",ranks])
    return path,part


def solve(root,exe,mpi,case,part,label,ranks,args):
    ck=root/(label+"-checkpoint")
    log=invoke(exe,mpi,root,label,["-case",case,"-partition",part,"-output",root/(label+".vtu"),
               "-checkpoint",ck,"-fsi_transfer_export",*args],ranks)
    return ck,log


def circuit(root,label,start,end,initial,scheme):
    path=root/(label+(f"_restart{start}" if start else "")+".csv")
    with path.open(newline="") as f:rows=list(csv.DictReader(f))
    assert [int(row["step"]) for row in rows]==list(range(start+1,end+1))
    rp=MODEL["proximal_resistance"];rd=MODEL["distal_resistance"];c=MODEL["compliance"];pd=MODEL["distal_pressure"]
    worst=0.;integration=0.;previous,older,rate=initial
    for row in rows:
        assert int(float(row["rcr_tag"]))==MODEL["tag"]
        q=lambda k:float(row[k])
        dt=q("accepted_dt");pc=q("endpoint_capacitor_pressure")
        sr=q("stage_capacitor_rate")
        defects=[abs(q("stage_rcr_pressure")-q("stage_capacitor_pressure")-rp*q("stage_rcr_flow")),
                 abs(q("endpoint_rcr_pressure")-pc-rp*q("endpoint_rcr_flow")),
                 abs(c*sr-q("stage_rcr_flow")+(q("stage_capacitor_pressure")-pd)/rd)]
        worst=max(worst,*defects)
        if scheme=="bdf2":
            a=(3*pc-4*previous+older)/(2*dt) if int(row["time_order"])==2 else (pc-previous)/dt
            integration=max(integration,abs(a-sr))
        else:
            # rho_infinity=.5: alpha_m=5/6, alpha_f=2/3,
            # gamma=2/3 for first-order generalized-alpha.
            am=5/6;af=2/3;gamma=2/3
            nr=rate+(sr-rate)/am
            integration=max(integration,abs(pc-previous-dt*((1-gamma)*rate+gamma*nr)),
                            abs(q("stage_capacitor_pressure")-((1-af)*previous+af*pc)))
            rate=nr
        older,previous=previous,pc
    assert worst<2e-8 and integration<2e-8,(worst,integration)
    return {"circuit_max_defect":worst,"integration_max_defect":integration,
            "last_capacitor":previous,"last_port_pressure":float(rows[-1]["endpoint_rcr_pressure"])}


def compare_global(a,b):
    return max(float(np.max(np.abs(np.asarray(a["global_state"][k])-b["global_state"][k]))) for k in GLOBALS)


def scheme_run(root,mesh,exe,mpi,scheme):
    root.mkdir();old=root/"old"
    case,part=setup(old,mesh,scheme,2,exe,mpi)
    native={"scheme":scheme,"rcr_count":1}
    ck,log=solve(old,exe,mpi,case,part,"partial",2,["-stop_after",3])
    check_steps(log,[1,2,3])
    data,fields,initial=read(mesh,part,ck,native)
    globals_=initial["global_state"]
    assert globals_["transfer_rcr_ports"][0]==2 and abs(globals_["rcr_capacitor"][2])>1e-8
    assert abs(globals_["rcr_capacitor"][0]-globals_["rcr_capacitor"][1])>1e-9
    baseline,log=solve(old,exe,mpi,case,part,"native",2,["-restart",ck]);check_steps(log,[4,5,6])
    _,bf,ba=read(mesh,part,baseline,native)
    circuit_ref=circuit(old,"native",3,6,globals_["rcr_capacitor"],scheme)
    p,t,r,a,tags,_=data
    face=a.neighbors>=0;marked=np.unique(np.r_[a.owners[face],a.neighbors[face]])
    marks={"source_manifest_sha256":initial["source_manifest_sha256"],"marked_cell_ids":(marked+1).tolist()}
    outcomes={}
    for label,budget,ranks in (("same",0,2),("refined",12,1)):
        derived=root/label
        rec=transform(mesh,derived,"refine",{"edge_policy":"interface","max_edges":max(1,budget),
                     "min_quality":.01 if budget else 1.},marks)
        assert bool(rec["operations"])==bool(budget) and verify(mesh,derived)==rec
        target=derived/"mesh";folder=root/(label+"-run")
        if label=="same":
            folder.mkdir();target_case,target_part=case,part
        else:target_case,target_part=setup(folder,target,scheme,ranks,exe,mpi)
        neutral=folder/"neutral";receipt=transfer(mesh,derived,part,ck,native,neutral)
        for key in GLOBALS:assert receipt["source"]["global_state"][key]==globals_[key]
        package=folder/"import";pack(target,neutral,target_part,package)
        for rank in range(ranks):
            with h5py.File(package/f"transfer_rank{rank}.h5") as h:
                for k in GLOBALS:np.testing.assert_array_equal(h[k][:],globals_[k])
        start=integrals(*data[:3],fields["physical"],fields["solid_displacement"],**PHYSICS)
        with np.load(neutral/"reference-state.npz",allow_pickle=False) as f:
            finish=integrals(f["points"],f["cells"],f["regions"],f["physical"],f["solid_displacement"],**PHYSICS)
        conservation=compare(start,finish)
        final,log=solve(folder,exe,mpi,target_case,target_part,"continued",ranks,["-fsi_import_state",package])
        check_steps(log,[4,5,6])
        _,state,audit=read(target,target_part,final,native)
        defects=circuit(folder,"continued",3,6,globals_["rcr_capacitor"],scheme)
        assert abs(defects["last_capacitor"]-audit["global_state"]["rcr_capacitor"][0])<2e-10
        assert abs(defects["last_port_pressure"]-audit["global_state"]["transfer_rcr_ports"][1])<2e-10
        if label=="same":
            err=max(difference(bf,state),compare_global(ba,audit));assert err<2e-8
            bad=folder/"bad-tag";shutil.copytree(package,bad)
            with h5py.File(bad/"transfer_rank0.h5","r+") as h:h["transfer_rcr_ports"][0]=999
            invoke(exe,mpi,folder,"bad-tag",["-case",target_case,"-partition",target_part,
                   "-output",folder/"bad.vtu","-fsi_import_state",bad],ranks,fail="RCR port tag/order mismatch")
            bad2=folder/"bad-history";shutil.copytree(package,bad2)
            with h5py.File(bad2/"transfer_rank0.h5","r+") as h:h["rcr_capacitor"][0]+=.01
            invoke(exe,mpi,folder,"bad-history",["-case",target_case,"-partition",target_part,
                   "-output",folder/"bad2.vtu","-fsi_import_state",bad2],ranks,fail="global clock/history differs")
        else:
            step4,log=solve(folder,exe,mpi,target_case,target_part,"step4",ranks,["-fsi_import_state",package,"-stop_after",4])
            check_steps(log,[4])
            resumed,log=solve(folder,exe,mpi,target_case,target_part,"resumed",ranks,["-restart",step4])
            check_steps(log,[5,6])
            _,other,other_a=read(target,target_part,resumed,native)
            err=max(difference(state,other),compare_global(audit,other_a));assert err<2e-8
        outcomes[label]={"cells":rec["output_tetrahedra"],"ranks":ranks,"state_max_error":err,
                         "circuit":defects,"conservation":conservation}
    row={"scheme":scheme,"source_ranks":2,"source_cells":len(t),"initial_RCR":{k:globals_[k] for k in GLOBALS},
         "baseline_circuit":circuit_ref,"outcomes":outcomes,"bad_tag_and_global_history_rejected":True}
    _write_json(root/"summary.json",row);print("rcr_transfer",json.dumps(row,allow_nan=False),flush=True)
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument("executable",type=Path);p.add_argument("mpiexec",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    geom={"type":"tube","stations":[{"x":0,"radius":1,"thickness":.2},{"x":3.5,"radius":1,"thickness":.2}],
          "sectors":12,"radial_layers":3,"wall_layers":2,"axial_size":.7}
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":geom});mesh=root/"mesh";build(root/"recipe.json",mesh)
    rows=[scheme_run(root/scheme,mesh,a.executable.resolve(),a.mpiexec.resolve(),scheme)
          for scheme in ("generalized_alpha","bdf2")]
    _write_json(root/"summary.json",{"schemes":rows})


if __name__=="__main__":main()
