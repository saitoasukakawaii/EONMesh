"""MESH-57B: actual two-port RCR-FSI neutral import and continuation.

All native histories and reduced pressures are produced by EONSim. The
geometry is a manufactured T-junction, not a clinical model.
"""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from eonmesh.bundle import _write_json
from eonmesh.native_state import read,transfer
from eonmesh.restart_bridge import pack
from eonmesh.state_conservation import integrals,compare
from eonmesh.transform import transform,verify
from tests.test_multiport_fixture import make_mesh
from tests.verify_restart_bridge import configuration,invoke,check_steps,difference,PHYSICS

MODELS=(
    dict(tag=101,proximal_resistance=2.,distal_resistance=4.,compliance=.5,
         distal_pressure=.01,initial_capacitor_pressure=.03),
    dict(tag=102,proximal_resistance=3.,distal_resistance=5.,compliance=.4,
         distal_pressure=.02,initial_capacitor_pressure=.045),
)
KEYS=("rcr_capacitor","transfer_rcr_ports")
TOL=2e-8


def prepare(root,mesh,scheme,ranks,exe,mpi,reverse=False):
    root.mkdir()
    case=configuration(mesh,scheme)
    case["fsi"]["steps"]=6
    case["fsi"]["pressure_face_history"]=True
    case["fsi"]["domains"]["rcr_outlets"]=[dict(m) for m in (MODELS[::-1] if reverse else MODELS)]
    case["fsi"]["inlet"]={"tag":1,"ramp_time":.006,"flow_rate":{
        "profile":"rectangle","axis":0,"lower":[0,-.5,-.5],"upper":[0,.5,.5],
        "mean":.01,"amplitude":.005,"period":.04}}
    if scheme=="generalized_alpha":case["time"]["rho_infinity"]=.5
    path=root/"case.json";_write_json(path,case)
    part=root/"part"
    invoke(exe,mpi,root,"prepare",["-case",path,"-prepare",part,"-parts",ranks])
    return path,part


def solve(root,exe,mpi,case,part,label,ranks,extra=()):
    ck=root/(label+"-checkpoint")
    log=invoke(exe,mpi,root,label,["-case",case,"-partition",part,"-output",root/(label+".vtu"),
        "-checkpoint",ck,"-fsi_transfer_export",*extra],ranks)
    return ck,log


def csv_rows(path):
    with path.open(newline="") as stream:return list(csv.DictReader(stream))


def circuit(root,label,start,end,initial,scheme,accepted):
    """Evaluate both RCR ODEs, time integration and independent face fluxes."""
    prefix=label+(f"_restart{start}" if start else "")
    rows=csv_rows(root/(prefix+".csv"))
    faces=csv_rows(root/(prefix+"_pressure_faces.csv"))
    assert [int(r["step"]) for r in rows]==list(range(start+1,end+1))
    indexed={}
    for face in faces:
        key=(int(face["step"]),int(face["tag"]))
        assert key not in indexed,key
        indexed[key]=face
    assert set(indexed)=={(i,m["tag"]) for i in range(start+1,end+1) for m in MODELS}
    reports={}
    for i,model in enumerate(MODELS):
        tag=model["tag"];suffix="_"+str(tag)
        rp,rd,c,pd=(model[k] for k in ("proximal_resistance","distal_resistance","compliance","distal_pressure"))
        previous,older,rate=initial["rcr_capacitor"][3*i:3*i+3]
        worst=0.;temporal=0.;face_error=0.;flux_max=0.
        for row in rows:
            assert int(float(row["rcr_tag"+suffix]))==tag
            face=indexed[(int(row["step"]),tag)]
            assert float(face["time"])==float(row["time"])
            def q(k):
                value=float(row[k+suffix])
                assert np.isfinite(value),(k,tag)
                return value
            dt=float(row["accepted_dt"]);pc=q("endpoint_capacitor_pressure")
            sr=q("stage_capacitor_rate")
            worst=max(worst,abs(c*sr-q("stage_rcr_flow")+(q("stage_capacitor_pressure")-pd)/rd))
            for kind in ("stage","endpoint"):
                flow=q(kind+"_rcr_flow");pressure=q(kind+"_rcr_pressure")
                worst=max(worst,abs(pressure-q(kind+"_capacitor_pressure")-rp*flow))
                face_error=max(face_error,abs(float(face[kind+"_outward_flow"])-flow),
                    abs(float(face[kind+"_prescribed_pressure"])-pressure),
                    abs(float(face[kind+"_pressure_power"])+pressure*flow))
            flux_max=max(flux_max,abs(q("endpoint_rcr_flow")))
            if scheme=="bdf2":
                assert int(row["time_order"])==2
                temporal=max(temporal,abs((3*pc-4*previous+older)/(2*dt)-sr))
            else:
                am,af,gamma=5/6,2/3,2/3
                nr=rate+(sr-rate)/am
                temporal=max(temporal,abs(pc-previous-dt*((1-gamma)*rate+gamma*nr)),
                             abs(q("stage_capacitor_pressure")-((1-af)*previous+af*pc)))
                rate=nr
            older,previous=previous,pc
        assert max(worst,temporal,face_error)<TOL,(tag,worst,temporal,face_error)
        assert flux_max>1e-9,(tag,flux_max)
        last_pressure=float(rows[-1]["endpoint_rcr_pressure"+suffix])
        g=accepted["global_state"]
        assert abs(previous-g["rcr_capacitor"][3*i])<2e-10
        assert abs(last_pressure-g["transfer_rcr_ports"][2*i+1])<2e-10
        reports[str(tag)]=dict(circuit_max_defect=worst,integration_max_defect=temporal,
            face_max_defect=face_error,max_abs_outlet_flow=flux_max,
            last_capacitor=previous,last_port_pressure=last_pressure)
    assert abs(reports["101"]["last_port_pressure"]-reports["102"]["last_port_pressure"])>1e-6
    return reports


def global_difference(a,b):
    return max(float(np.max(np.abs(np.asarray(a["global_state"][k])-b["global_state"][k]))) for k in KEYS)


def run(root,mesh,exe,mpi,scheme):
    root.mkdir()
    old=root/"old";case,part=prepare(old,mesh,scheme,2,exe,mpi)
    cfg={"scheme":scheme,"rcr_count":2}
    ck,log=solve(old,exe,mpi,case,part,"partial",2,["-stop_after",3]);check_steps(log,[1,2,3])
    data,fields,initial=read(mesh,part,ck,cfg)
    g=initial["global_state"]
    np.testing.assert_array_equal(g["transfer_rcr_ports"][::2],[101,102])
    assert max(abs(x) for x in g["rcr_capacitor"][2::3])>1e-8
    assert abs(g["rcr_capacitor"][0]-g["rcr_capacitor"][3])>1e-6
    assert np.max(np.abs(fields["physical"][:,:3]))>0
    baseline,log=solve(old,exe,mpi,case,part,"native",2,["-restart",ck]);check_steps(log,[4,5,6])
    _,bf,ba=read(mesh,part,baseline,cfg)
    ref_circuit=circuit(old,"native",3,6,g,scheme,ba)
    p,t,r,a,tags,_=data
    face=a.neighbors>=0
    marked=np.unique(np.r_[a.owners[face],a.neighbors[face]])
    marks={"source_manifest_sha256":initial["source_manifest_sha256"],"marked_cell_ids":(marked+1).tolist()}
    before=integrals(*data[:3],fields["physical"],fields["solid_displacement"],**PHYSICS)
    outcomes={}
    for label,budget,ranks in (("same",0,2),("refined",12,1)):
        derived=root/label
        rec=transform(mesh,derived,"refine",{"edge_policy":"interface","max_edges":max(1,budget),
            "min_quality":.01 if budget else 1.},marks)
        assert bool(rec["operations"])==bool(budget) and verify(mesh,derived)==rec
        target=derived/"mesh";folder=root/(label+"-run")
        if budget:
            # The solver must sort declarations independently by physical tag.
            target_case,target_part=prepare(folder,target,scheme,ranks,exe,mpi,reverse=True)
        else:
            folder.mkdir();target_case,target_part=case,part
        neutral=folder/"neutral";receipt=transfer(mesh,derived,part,ck,cfg,neutral)
        for k in KEYS:np.testing.assert_array_equal(receipt["source"]["global_state"][k],g[k])
        package=folder/"import";pack(target,neutral,target_part,package)
        for rank in range(ranks):
            with h5py.File(package/f"transfer_rank{rank}.h5") as h:
                for k in KEYS:np.testing.assert_array_equal(h[k][:],g[k])
        with np.load(neutral/"reference-state.npz",allow_pickle=False) as f:
            after=integrals(f["points"],f["cells"],f["regions"],f["physical"],f["solid_displacement"],**PHYSICS)
        conservation=compare(before,after)
        final,log=solve(folder,exe,mpi,target_case,target_part,"continued",ranks,["-fsi_import_state",package])
        assert "fsi_transfer_import accepted_step=3" in log
        check_steps(log,[4,5,6])
        _,state,audit=read(target,target_part,final,cfg)
        assert audit["checkpoint"]["step"]==6
        defects=circuit(folder,"continued",3,6,g,scheme,audit)
        if not budget:
            err=max(difference(bf,state),global_difference(ba,audit))
        else:
            step4,log=solve(folder,exe,mpi,target_case,target_part,"step4",ranks,["-fsi_import_state",package,"-stop_after",4])
            check_steps(log,[4])
            resumed,log=solve(folder,exe,mpi,target_case,target_part,"resumed",ranks,["-restart",step4])
            check_steps(log,[5,6])
            _,other,other_a=read(target,target_part,resumed,cfg)
            err=max(difference(state,other),global_difference(audit,other_a))
        assert err<TOL,(label,err)
        outcomes[label]=dict(target_cells=rec["output_tetrahedra"],target_ranks=ranks,
            state_max_error=err,circuit=defects,conservation=conservation)
    summary=dict(scheme=scheme,source_cells=len(t),source_ranks=2,initial_rcr={k:g[k] for k in KEYS},
        native_control=ref_circuit,outcomes=outcomes,physical_continuation_verified=True)
    _write_json(root/"summary.json",summary)
    print("multiport_restart",json.dumps(summary,allow_nan=False),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("executable","mpiexec","out"):parser.add_argument(name,type=Path)
    a=parser.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    mesh=make_mesh(root/"geometry")
    summaries=[]
    for scheme in ("bdf2","generalized_alpha"):
        summaries.append(run(root/scheme,mesh,a.executable.resolve(),a.mpiexec.resolve(),scheme))
        _write_json(root/"summary.json",dict(schemes=summaries))


if __name__=="__main__":main()
