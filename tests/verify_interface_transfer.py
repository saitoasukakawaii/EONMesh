"""Reuse the actual coarse FSI outputs from the endpoint-indicator campaign."""
import argparse
import json
from pathlib import Path
import numpy as np

from eonmesh.bundle import _read,_write_json,_hash,check
from eonmesh.partition import _load
from eonmesh.domains import split,interface_pairs
from eonmesh.transform import transform,verify
from eonmesh.prolong import transfer
from verify_fsi_indicator import solve,CFG
from eonmesh.fsi_estimate import estimate_fsi


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable",type=Path);parser.add_argument("mpiexec",type=Path)
    parser.add_argument("solver_source",type=Path);parser.add_argument("previous",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    prev=args.previous.resolve();root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    mesh=prev/"mesh"
    coarse=prev/"coarse"
    baseline=json.loads((prev/"summary.json").read_text())["before"]
    indicator=json.loads((coarse/"indicator.json").read_text())
    xyz,t,r,a,tags,_=_load(mesh)
    interface=a.neighbors>=0
    adjacent=np.unique(np.r_[a.owners[interface],a.neighbors[interface]])
    eta=np.asarray(indicator["eta_squared"])
    # Explicitly mark interface-adjacent cells, ordered by endpoint indicator;
    # this is a targeted geometry experiment rather than a new error bound.
    ids=adjacent[np.lexsort((adjacent,-eta[adjacent]))]
    marks={"source_manifest_sha256":_hash(mesh/"manifest.json"),"marked_cell_ids":(ids+1).tolist()}
    _write_json(root/"interface-marks.json",marks)
    derived=root/"interface"
    rec=transform(mesh,derived,"refine",{"edge_policy":"interface","parts":4,
                     "workers":4,"max_edges":35},marks)
    assert rec["operations"] and verify(mesh,derived)==rec
    target=derived/"mesh"
    p,c,s,b,newtags,_=_load(target)
    domains=split(p,c,s,b,newtags);pairs=interface_pairs(*domains)-1
    assert len(pairs)>baseline["interface_nodes"]
    levels=[]
    for time,suffix in ((.006,"_step3"),(.010,"")):
        fluid=coarse/f"fsi{suffix}.vtu";solid=coarse/f"fsi{suffix}_solid.vtu"
        assert fluid.is_file() and solid.is_file(),(fluid,solid)
        levels.append({"time":time,"domains":{
            "fluid":{"path":str(fluid),"point_fields":["velocity","pressure","mesh_displacement",
                        "mesh_velocity","fluid_algorithmic_acceleration","mesh_algorithmic_acceleration"],
                     "cell_fields":[],"coordinate_displacement":"mesh_displacement"},
            "solid":{"path":str(solid),"point_fields":["velocity","displacement","algorithmic_acceleration"],
                     "cell_fields":[],"coordinate_displacement":"displacement"}}})
    spec=root/"history-spec.json";_write_json(spec,{"version":1,"levels":levels})
    receipt=transfer(mesh,derived,spec,root/"history")
    jumps=[]
    for level in receipt["levels"]:
        f=_read(root/"history"/level["domains"]["fluid"]["file"])
        q=_read(root/"history"/level["domains"]["solid"]["file"])
        assert np.array_equal(f.points,domains[0].points)
        assert np.array_equal(q.points,domains[1].points)
        v=float(np.max(np.abs(f.point_data["velocity"][pairs[:,0]]-q.point_data["velocity"][pairs[:,1]])))
        d=float(np.max(np.abs(f.point_data["mesh_displacement"][pairs[:,0]]-q.point_data["displacement"][pairs[:,1]])))
        assert v<1e-10 and d<1e-10
        jumps.append({"time":level["time"],"max_velocity_jump":v,"max_displacement_jump":d})
    summary={"input_cells":len(t),"output_cells":len(c),"interface_nodes_before":baseline["interface_nodes"],
             "interface_nodes_after":len(pairs),"interface_edges":len(rec["operations"]),
             "time_levels":len(receipt["levels"]),"history_interface_jumps":jumps,
             "max_reference_integral_error":max(max(item["absolute_error"])
                 for level in receipt["levels"] for domain in level["domains"].values()
                 for item in domain["integrals"].values()),
             "scope":"reference history transfer; new solve starts from initial conditions, not restart"}
    _write_json(root/"summary.json",summary)
    print("interface_transfer",json.dumps(summary,allow_nan=False),flush=True)
    report,new=solve(args.executable.resolve(),args.mpiexec.resolve(),args.solver_source.resolve(),
                     root/"resolved",target)
    assert new["interface_nodes"]==len(pairs)
    momentum_cfg={**CFG,"endpoint_momentum":{"fluid_density":1.,"solid_density":1.}}
    for label,source,folder in (("before",mesh,coarse),("after",target,root/"resolved")):
        m=estimate_fsi(source,folder/"fsi.vtu",folder/"fsi_solid.vtu",momentum_cfg)
        assert np.isclose(sum(m["eta_squared"]),sum(m["components"].values()),rtol=1e-12)
        _write_json(root/(label+"-momentum.json"),m)
        summary[label+"_endpoint_momentum"]={k:v for k,v in m["components"].items() if "momentum" in k}
    summary["before"]=baseline;summary["after"]=new
    summary["indicator_ratio"]=new["eta_squared"]/baseline["eta_squared"]
    _write_json(root/"summary.json",summary)
    print("interface_resolve",json.dumps(summary,allow_nan=False),flush=True)


if __name__=="__main__":main()
