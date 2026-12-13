"""Run a new small scalar fixture and prove that completed solves are reused."""
import argparse
import json
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from benchmark_large_mesh import grid
from eonmesh.bundle import build,_write_json
from eonmesh.quality import analyze
from eonmesh.cycle import run
from eonmesh.hessian import export


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("solver",type=Path);parser.add_argument("out",type=Path)
    a=parser.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    p,t=grid(3);r=np.full(len(t),10);q=analyze(p,t,r)
    np.savez(root/"cube.npz",format=np.array(1),points=p,cells=t,regions=r,
             exterior_faces=q.faces,exterior_tags=np.full(len(q.faces),3))
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":{"type":"tet_mesh","path":"cube.npz"}})
    source=root/"mesh";build(root/"recipe.json",source)
    cfg={"max_levels":3,"max_cells":10000,"eta_target":0.,"theta":.6,
         "refine":{"max_edges":25,"parts":4,"workers":4}}
    first=run(source,root/"cycle",a.solver,cfg)
    assert len(first["levels"])==3
    blocked=Mock(side_effect=AssertionError("repeated accepted solve"))
    second=run(source,root/"cycle",a.solver,cfg,_solver=blocked)
    assert second["reused_levels"]==3
    blocked.assert_not_called()
    metric=export(source,root/"cycle"/"level-0000"/"solution.vtu",root/"recovered",
                  {"min_size_m":.025,"max_size_m":.5,"interpolation_tolerance":.01})
    assert metric["marked_cell_ids"]
    summary={"levels":first["levels"],"reused_levels":second["reused_levels"],
             "stop_reason":first["stop_reason"],"recovery_fit":metric["fit"],
             "recovery_marks":len(metric["marked_cell_ids"])}
    _write_json(root/"summary.json",summary)
    print("adaptive_cycle",json.dumps(summary,allow_nan=False),flush=True)


if __name__=="__main__":main()
