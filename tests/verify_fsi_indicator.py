"""Real EONSim endpoint indicators and protected FSI refinement.

Reuse one completed coarse solve, then solve the derived reference mesh
from initial conditions. No projection of transient state or clinical claim.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from eonmesh.bundle import build,check,_write_json,_hash
from eonmesh.fsi_estimate import estimate_fsi
from eonmesh.transform import transform,verify

CFG={"viscosity":1.,"young":100.,"poisson":.3,"traction_scale_pa":1.,
     "velocity_scale_m_s":.01,"length_scale_m":1.,"theta":.5}


def solve(exe,mpi,source,root,mesh):
    sys.path.insert(0,str(source/"tests"))
    from verify_fsi_inlet import Runner
    root.mkdir(parents=True,exist_ok=False)
    q=check(mesh)
    cfg=json.loads((mesh/"eonsim.json").read_text())
    cfg["mesh"]=str(mesh/"fluid.msh")
    f=cfg["fsi"];f["domains"]["solid_mesh"]=str(mesh/"solid.msh")
    f.update(material="neo_hookean",density=1,viscosity=1,solid_density=1,
             young=100,poisson=.3,dt=.002,steps=5,pressure=0,output_interval=1,
             stabilization_tau=.05,inlet={"tag":1,"ramp_time":.006,
               "flow_rate":{"profile":"circle","axis":0,"center":[0,0,0],"radius":1,
                            "mean":.01,"amplitude":.005,"period":.04}})
    cfg["time"]={"scheme":"generalized_alpha"}
    cfg["solver"]={"relative_tolerance":1e-11,"absolute_tolerance":1e-13,"maximum_iterations":30}
    runner=Runner(exe,mpi,root,timeout=300,interface_area=q["patches"]["3"]["area_m2"])
    start=time.perf_counter()
    state,rows,_=runner.solve("fsi",cfg,1)
    elapsed=time.perf_counter()-start
    assert len(rows)==5
    report=estimate_fsi(mesh,root/"fsi.vtu",root/"fsi_solid.vtu",CFG)
    assert report["max_interface_displacement_jump_m"]<1e-10
    assert report["max_interface_velocity_jump_m_s"]<1e-10
    assert report["min_fluid_J"]>0 and report["min_solid_J"]>0
    assert max(abs(row["stage_mass_residual"]) for row in rows)<1e-9
    assert report["marked_cell_ids"] and sum(report["eta_squared"])>0
    assert np.isclose(sum(report["eta_squared"]),sum(report["components"].values()),rtol=1e-12)
    _write_json(root/"indicator.json",report)
    return report,{"tetrahedra":q["tetrahedra"],"interface_nodes":q["interface_nodes"],
                   "solve_seconds":elapsed,"eta_squared":sum(report["eta_squared"]),
                   "components":report["components"],"per_region_eta_squared":report["per_region_eta_squared"],
                   "marked":len(report["marked_cell_ids"]),"mass_residual":max(abs(row["stage_mass_residual"]) for row in rows),
                   "max_interface_displacement_jump_m":report["max_interface_displacement_jump_m"],
                   "max_interface_velocity_jump_m_s":report["max_interface_velocity_jump_m_s"],
                   "min_fluid_J":report["min_fluid_J"],"min_solid_J":report["min_solid_J"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable",type=Path);p.add_argument("mpiexec",type=Path)
    p.add_argument("solver_source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    geom={"type":"tube","stations":[{"x":0,"radius":1,"thickness":.2},
               {"x":4,"radius":1,"thickness":.2}],"sectors":12,"radial_layers":3,
          "axial_size":.8,"wall_layers":2}
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":geom})
    mesh=root/"mesh";build(root/"recipe.json",mesh)
    report,base=solve(a.executable.resolve(),a.mpiexec.resolve(),a.solver_source.resolve(),root/"coarse",mesh)
    summary={"before":base,"scope":"endpoint indicator only; re-solve from initial state"}
    _write_json(root/"summary.json",summary)
    print("fsi_indicator_before",json.dumps(base,allow_nan=False),flush=True)
    derived=root/"derived"
    rec=transform(mesh,derived,"refine",{"parts":4,"workers":4,"max_edges":100},report)
    assert rec["operations"] and verify(mesh,derived)==rec
    summary["accepted_edges"]=len(rec["operations"])
    summary["cross_partition_edges"]=sum(len(x["owner_partitions"])>1 for x in rec["operations"])
    _write_json(root/"summary.json",summary)
    after,new=solve(a.executable.resolve(),a.mpiexec.resolve(),a.solver_source.resolve(),root/"refined",derived/"mesh")
    assert new["interface_nodes"]==base["interface_nodes"]
    assert new["tetrahedra"]>base["tetrahedra"]
    summary["after"]=new
    summary["indicator_ratio"]=new["eta_squared"]/base["eta_squared"]
    _write_json(root/"summary.json",summary)
    print("fsi_indicator",json.dumps(summary,allow_nan=False),flush=True)


if __name__=="__main__":main()
