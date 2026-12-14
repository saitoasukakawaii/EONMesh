"""Actual EONSim v3 partial checkpoint, neutral mapping and native same-mesh restart."""
import argparse
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import h5py

from eonmesh.bundle import build,check,_write_json,_hash
from eonmesh.partition import _load
from eonmesh.domains import split
from eonmesh.native_state import audit,read,transfer,generation
from eonmesh.transform import transform,verify
from eonmesh.fsi_estimate import estimate_fsi
from eonmesh.adaptive_accept import assess
from verify_fsi_indicator import CFG


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable",type=Path);p.add_argument("mpiexec",type=Path)
    p.add_argument("solver_source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.solver_source.resolve()/"tests"))
    from verify_fsi_inlet import Runner,error
    geom={"type":"tube","stations":[{"x":0,"radius":1,"thickness":.2},
                {"x":4,"radius":1,"thickness":.2}],"sectors":12,"radial_layers":3,
          "axial_size":.8,"wall_layers":2}
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":geom})
    mesh=root/"mesh";quality=build(root/"recipe.json",mesh)
    cfg=json.loads((mesh/"eonsim.json").read_text())
    cfg["mesh"]=str(mesh/"fluid.msh")
    f=cfg["fsi"];f["domains"]["solid_mesh"]=str(mesh/"solid.msh")
    f.update(material="neo_hookean",density=1,viscosity=1,solid_density=1,young=100,
             poisson=.3,dt=.002,steps=5,pressure=0,output_interval=1,stabilization_tau=.05,
             inlet={"tag":1,"ramp_time":.006,"flow_rate":{"profile":"circle","axis":0,
                       "center":[0,0,0],"radius":1,"mean":.01,"amplitude":.005,"period":.04}})
    cfg["time"]={"scheme":"generalized_alpha"}
    cfg["solver"]={"relative_tolerance":1e-11,"absolute_tolerance":1e-13,"maximum_iterations":30}
    work=root/"solver";run=Runner(a.executable.resolve(),a.mpiexec.resolve(),work,
                        timeout=180,interface_area=quality["patches"]["3"]["area_m2"])
    checkpoint=root/"checkpoint"
    partial,rows,_=run.solve("partial",cfg,2,["-checkpoint",checkpoint,"-stop_after",3])
    assert len(rows)==3
    opts={"scheme":"generalized_alpha","rcr_count":0}
    native=work/"part-2"
    original,fields,receipt=read(mesh,native,checkpoint,opts)
    assert receipt["checkpoint"]["step"]==3 and abs(receipt["checkpoint"]["time"]-.006)<1e-15
    _write_json(root/"audit.json",receipt)
    print("native_audit",json.dumps(receipt,allow_nan=False),flush=True)
    # Same native mesh: let EONSim, not Python, validate its signature and
    # reduced state. This continuation is not the new-mesh neutral import.
    resumed,rest,_=run.solve("resumed",cfg,2,["-restart",checkpoint])
    full,allrows,_=run.solve("full",cfg,2)
    assert len(rest)==2 and len(allrows)==5
    native_restart_error=error(resumed,full)
    assert native_restart_error<2e-8
    p,t,r,analysis,tags,_=original
    interface=analysis.neighbors>=0
    marked=np.unique(np.r_[analysis.owners[interface],analysis.neighbors[interface]])
    derived=root/"derived"
    rec=transform(mesh,derived,"refine",{"edge_policy":"interface","parts":2,
            "max_edges":20}, {"source_manifest_sha256":receipt["source_manifest_sha256"],
            "marked_cell_ids":(marked+1).tolist()})
    assert rec["operations"] and verify(mesh,derived)==rec
    result=transfer(mesh,derived,native,checkpoint,opts,root/"neutral")
    assert result["native_restart_compatible"] is False
    with np.load(root/"neutral"/"reference-state.npz",allow_pickle=False) as state:
        for k,v in fields.items():
            np.testing.assert_array_equal(state[k][:len(p)],v)
            for op in rec["operations"]:
                i,j=op["edge"]
                np.testing.assert_array_equal(state[k][op["midpoint"]],.5*v[i]+.5*v[j])
    # Negative test modifies a copied accepted clock, not the real source.
    bad=root/"bad-checkpoint";shutil.copytree(checkpoint,bad)
    gen,_=generation(bad)
    with h5py.File(gen/"state_rank1.h5","r+") as file:file["clock"][0]+=.001
    try:audit(mesh,native,bad,opts)
    except ValueError as exc:assert "clock" in str(exc),str(exc)
    else:raise AssertionError("corrupt clock was accepted")
    # Change only a physical exterior tag in a copy of a real native partition.
    # Node IDs, cell connectivity, clock and checkpoint remain identical.
    bad_partition=root/"bad-partition-tag";shutil.copytree(native,bad_partition)
    changed=False
    for rank_file in sorted(bad_partition.glob("rank_*.h5")):
        with h5py.File(rank_file,"r+") as file:
            if len(file["face_tags"]):
                file["face_tags"][0]=2147483647
                changed=True
                break
    assert changed,"fixture has no native exterior faces"
    try:audit(mesh,bad_partition,checkpoint,opts)
    except ValueError as exc:assert "exterior faces/tags" in str(exc),str(exc)
    else:raise AssertionError("corrupt exterior physical tag was accepted")
    summary={"ranks":2,"accepted_step":receipt["checkpoint"]["step"],"accepted_time":receipt["checkpoint"]["time"],
             "native_same_mesh_restart_max_error":native_restart_error,"max_ghost_absolute_error":receipt["max_ghost_absolute_error"],
             "source_cells":len(t),"target_cells":result["target_cells"],"target_points":result["target_points"],
             "max_reference_integral_error":max(max(v["absolute_error"]) for row in result["integrals"].values() for v in row.values()),
             "native_restart_compatible":False,"negative_clock_rejected":True,
             "negative_exterior_tag_rejected":True}
    _write_json(root/"summary.json",summary)
    print("native_transfer",json.dumps(summary,allow_nan=False),flush=True)


if __name__=="__main__":main()
