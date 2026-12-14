"""New two-window FSI fixture, actual continuations and no-solve resume."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from eonmesh.bundle import build,_write_json
from eonmesh.native_state import read
from eonmesh.fsi_cycle import run
from verify_restart_bridge import configuration,invoke,check_steps,INDICATOR


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable",type=Path);parser.add_argument("mpiexec",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    mesh=root/"mesh"
    geom={"type":"tube","stations":[{"x":0,"radius":1,"thickness":.2},
              {"x":3.2,"radius":1,"thickness":.2}],"sectors":10,"radial_layers":3,
          "axial_size":.65,"wall_layers":2}
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":geom})
    build(root/"recipe.json",mesh)
    exe=a.executable.resolve();mpi=a.mpiexec.resolve()
    # A distinct 7-step fixture (not a repeated previous 5-step calculation).
    case=configuration(mesh,"generalized_alpha");case["fsi"]["steps"]=7
    case_path=root/"case.json";_write_json(case_path,case)
    part=root/"part-2";checkpoint=root/"initial"
    invoke(exe,mpi,root,"prepare",["-case",case_path,"-prepare",part,"-parts",2])
    log=invoke(exe,mpi,root,"initial",["-case",case_path,"-partition",part,"-output",root/"initial.vtu",
                "-checkpoint",checkpoint,"-fsi_transfer_export","-stop_after",3],2)
    check_steps(log,[1,2,3])
    cfg={"stop_steps":[5,7],"max_cells":10000,"indicator":INDICATOR,
         # Deliberately stringent negative-control gate, to verify rollback
         # rather than invent a claim that arbitrary refinement improves FSI.
         "policy":{"min_total_reduction":.999999},
         "strategies":[{"name":"interior","scope":"all","theta":.5,
                        "refine":{"edge_policy":"interior","max_edges":12}},
                       {"name":"interface","scope":"interface","theta":.7,
                        "refine":{"edge_policy":"interface","max_edges":12}},
                       {"name":"duplicate-interior","scope":"all","theta":.5,
                        "refine":{"edge_policy":"interior","max_edges":12}}]}
    dest=root/"cycle"
    args=(mesh,part,checkpoint,case_path,exe,mpi,cfg,dest)
    first=run(*args,max_windows=1)
    assert len(first["windows"])==1 and not first["finished"],first
    w=first["windows"][0]
    assert w["selected"]=="baseline" and w["end"]["step"]==5,w
    assert w["candidates"]["interior"]["status"]=="rejected",w
    assert w["candidates"]["interface"]["status"]=="rejected",w
    assert w["candidates"]["duplicate-interior"]["status"]=="duplicate",w
    second=run(*args)
    assert second["finished"] and len(second["windows"])==2,second
    assert second["reused_attempts"]==4,second
    assert second["windows"][1]["start"]["step"]==5
    assert second["windows"][1]["end"]["step"]==7
    assert second["windows"][1]["selected"]=="baseline"
    for window in second["windows"]:
        assert all(window["candidates"][n]["status"]=="rejected" for n in ("interior","interface")),window
        assert window["candidates"]["duplicate-interior"]["status"]=="duplicate",window
    with patch("eonmesh.fsi_cycle._execute",side_effect=AssertionError("completed attempt must not invoke solver")) as blocked:
        final=run(*args);blocked.assert_not_called()
    assert final["new_attempts"]==0 and final["reused_attempts"]==8,final
    selected=dest/final["windows"][-1]["selected_checkpoint"]
    _,_,receipt=read(mesh,part,selected,{"scheme":"generalized_alpha"})
    assert receipt["checkpoint"]["step"]==7
    # Reuse of a changed completed artifact must fail before another solve.
    log=dest/"window-0000"/"baseline"/"solve.log"
    original=log.read_text();log.write_text(original+"tampered\n")
    try:
        with patch("eonmesh.fsi_cycle._execute",side_effect=AssertionError("tampered attempt must not rerun")):
            try:run(*args)
            except ValueError as exc:assert "identity or files changed" in str(exc),str(exc)
            else:raise AssertionError("tampered completed attempt accepted")
    finally:log.write_text(original)
    report={"first_invocation":first,"second_invocation":second,"complete_resume":final,
            "tampered_completed_attempt_rejected":True}
    _write_json(root/"summary.json",report)
    print("fsi_cycle",json.dumps(report,allow_nan=False),flush=True)


if __name__=="__main__":main()
