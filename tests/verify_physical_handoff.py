"""Independent manufactured CFD and short coupled FSI solves on EONMesh meshes."""
import argparse
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from eonmesh.bundle import build, check


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8")


def tube(root, fsi):
    geom = {"type":"tube","stations":[{"x":0,"radius":1},{"x":4,"radius":1}],
            "sectors":12,"radial_layers":2,"axial_size":1}
    if fsi:
        for s in geom["stations"]:
            s["thickness"] = .2
        geom["wall_layers"] = 1
    root.mkdir(parents=True,exist_ok=False)
    recipe = root / "recipe.json"
    save(recipe, {"version":1,"units":"m","geometry":geom})
    mesh = root / "mesh"
    quality = build(recipe, mesh)
    assert check(mesh) == quality
    return mesh, quality


def command(args, log):
    with log.open("w") as out:
        process = subprocess.run(list(map(str,args)),stdout=out,stderr=subprocess.STDOUT,timeout=180)
    result = log.read_text()
    if process.returncode:
        raise RuntimeError(result[-6000:])
    return result


def cfd(exe, mpi, root):
    mesh, quality = tube(root, False)
    cfg = {"mesh":str(mesh/"fluid.msh"),"output":str(root/"solution.vtu"),
           "fluid":{"mode":"stokes","density":1,"viscosity":1,"boundaries":[
               {"tag":1,"type":"velocity","value":[.1,0,0]},
               {"tag":3,"type":"velocity","value":[.1,0,0]},
               {"tag":2,"type":"pressure","value":.2}]},
           "solver":{"relative_tolerance":1e-10,"absolute_tolerance":1e-12,"maximum_iterations":30}}
    recipe = root/"case.json"
    save(recipe,cfg)
    records = {}
    for ranks in (1,2):
        part = root/f"part-{ranks}"
        command([exe,"-case",recipe,"-prepare",part,"-parts",ranks],root/f"prepare-{ranks}.log")
        output = root/f"solution-{ranks}.vtu"
        text = command([mpi,"-n",ranks,exe,"-case",recipe,"-partition",part,"-output",output],
                       root/f"solve-{ranks}.log")
        assert "status=success" in text
        owned = {}
        for rank in range(ranks):
            path = output if ranks==1 else output.with_name(output.stem+f"_rank{rank}.vtu")
            arrays = {a.attrib["Name"]:np.fromstring(a.text,sep=" ") for a in
                      ET.parse(path).findall(".//PointData/DataArray")}
            for i,node in enumerate(arrays["mesh_node_id"]):
                if arrays["owner"][i] == rank:
                    assert int(node) not in owned
                    owned[int(node)] = np.r_[arrays["velocity"][3*i:3*i+3],arrays["pressure"][i]]
        assert len(owned) == quality["points"]
        errors = [float(np.max(abs(v-np.array([.1,0,0,.2])))) for v in owned.values()]
        assert max(errors)<2e-8, max(errors)
        flux = {int(tag):float(q) for tag,_,q,_ in re.findall(
            r"boundary_tag=(\d+) area=(\S+) outward_flow=(\S+) mean_pressure=(\S+)",text)}
        assert set(flux)=={1,2,3},flux
        target = .1*quality["patches"]["1"]["area_m2"]
        assert abs(flux[1]+target)<2e-8 and abs(flux[2]-target)<2e-8 and abs(flux[3])<2e-8
        records[ranks]=owned
        print("CFD",ranks,"analytic_max_error",max(errors),"net_flux",sum(flux.values()),flush=True)
    assert records[1].keys()==records[2].keys()
    error = max(float(np.max(abs(records[1][k]-records[2][k]))) for k in records[1])
    assert error<2e-8
    return {"tetrahedra":quality["tetrahedra"],"mpi_max_error":error,
            "case":"manufactured uniform axial velocity and constant pressure; not no-slip pipe flow"}


def fsi(exe, mpi, root, source):
    mesh, quality = tube(root, True)
    sys.path.insert(0,str(source/"tests"))
    from verify_fsi_inlet import Runner, error

    cfg = json.loads((mesh/"eonsim.json").read_text())
    cfg["mesh"] = str(mesh/"fluid.msh")
    f = cfg["fsi"]
    f["domains"]["solid_mesh"] = str(mesh/"solid.msh")
    f.update(material="neo_hookean",density=1,viscosity=1,solid_density=1,young=100,
             poisson=.3,dt=.002,steps=5,pressure=0,output_interval=1,stabilization_tau=.05,
             inlet={"tag":1,"ramp_time":.006,"flow_rate":{"profile":"circle","axis":0,
                "center":[0,0,0],"radius":1,"mean":.01,"amplitude":.005,"period":.04}})
    cfg["time"] = {"scheme":"generalized_alpha"}
    cfg["solver"] = {"relative_tolerance":1e-11,"absolute_tolerance":1e-13,"maximum_iterations":30}
    runner = Runner(exe,mpi,root,timeout=180,interface_area=quality["patches"]["3"]["area_m2"])
    one, rows, _ = runner.solve("fsi-one",cfg,1)
    two, parallel, _ = runner.solve("fsi-two",cfg,2)
    assert len(rows)==len(parallel)==5
    peak_mass = max(abs(row["stage_mass_residual"]) for row in rows)
    assert peak_mass<1e-9,peak_mass
    max_flux_error = 0.
    for row in rows:
        t=row["time"]
        x=min(1.,t/.006)
        target=x**3*(10-15*x+6*x*x)*(.01+.005*math.sin(2*math.pi*t/.04))
        max_flux_error=max(max_flux_error,abs(row["endpoint_inlet_flow"]-target))
    assert max_flux_error<1e-12
    # Match fluid ALE displacement and solid displacement/velocity on every
    # shared global interface node, independently of partition layout.
    fluid_ids = {node for solid,node,name in one if not solid and name=="mesh_displacement"}
    solid_ids = {node for solid,node,name in one if solid and name=="displacement"}
    shared = fluid_ids & solid_ids
    assert len(shared)==quality["interface_nodes"],(len(shared),quality["interface_nodes"])
    jump = max(max(abs(a-b) for a,b in zip(one[False,n,"mesh_displacement"],one[True,n,"displacement"]))
               for n in shared)
    velocity_jump = max(max(abs(a-b) for a,b in zip(one[False,n,"velocity"],one[True,n,"velocity"]))
                        for n in shared)
    peak = max(float(np.linalg.norm(one[True,n,"displacement"])) for n in shared)
    mpi_error = error(one,two)
    assert jump<1e-10 and velocity_jump<1e-10 and peak>1e-9 and mpi_error<2e-8
    result = {"tetrahedra":quality["tetrahedra"],"steps":len(rows),"interface_nodes":len(shared),
              "max_inlet_flux_error":max_flux_error,"peak_mass_residual":peak_mass,
              "interface_displacement_jump":jump,"interface_velocity_jump":velocity_jump,
              "peak_displacement":peak,"mpi_max_error":mpi_error}
    print("FSI",json.dumps(result),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable",type=Path)
    p.add_argument("mpiexec",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    root=a.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    result={"cfd":cfd(a.executable.resolve(),a.mpiexec.resolve(),root/"cfd")}
    save(root/"physical.json",result)
    result["fsi"]=fsi(a.executable.resolve(),a.mpiexec.resolve(),root/"fsi",a.source.resolve())
    save(root/"physical.json",result)
    print("Manufactured CFD and short nonzero coupled FSI handoff passed; not clinical validation.")


if __name__=="__main__":
    main()
