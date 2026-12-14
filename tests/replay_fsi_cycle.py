"""Reuse exact prior cross-mesh restart evidence; never call EONSim."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from eonmesh.bundle import _write_json
from eonmesh.native_state import settings as native_settings,read
from eonmesh.fsi_cycle import _history,_audit_snapshots,_indicator,_selection
from eonmesh.fsi_estimate import settings as indicator_settings
from verify_restart_bridge import INDICATOR


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();root=args.archive.resolve()/"restart";rows=[]
    cfg=indicator_settings(INDICATOR)
    for scheme in ("generalized_alpha","bdf2"):
        folder=root/scheme;source=root/"mesh";target=folder/"derived"/"mesh"
        native=native_settings({"scheme":scheme})
        _,_,initial=read(source,folder/"part-2",folder/"partial-checkpoint",native)
        baseline=folder;new=folder/"new-2"
        outcomes=[]
        for mesh,run,stem in ((source,baseline,"native-resume"),(target,new,"continued")):
            part=run/"part-2";ck=run/(stem+"-checkpoint")
            data,fields,audit=read(mesh,part,ck,native)
            assert audit["global_state"]["transfer_physics_signature"]==initial["global_state"]["transfer_physics_signature"]
            with TemporaryDirectory() as tmp:
                q=Path(tmp)
                shutil.copyfile(run/(stem+".log"),q/"solve.log")
                shutil.copyfile(run/(stem+"_restart3.csv"),q/"solution_restart3.csv")
                clock=_history(q,3,5,.002,.006,1e-9,scheme)
            snap=_audit_snapshots(run,stem,part,ck,native)
            outcomes.append({"status":"completed","cells":len(data[1]),"indicator":_indicator(data,fields,cfg),
                             "history":clock,"snapshots":snap,"audit":audit})
        a,b=outcomes
        assert a["history"]["clock"]==b["history"]["clock"]
        decision,front,selected=_selection(a,{"refined":b},{})
        assert selected=="baseline" and not front and decision["refined"]["status"]=="rejected"
        summary={"scheme":scheme,"selected":selected,"gate":decision["refined"]["decision"],
                 "baseline_snapshot_error":a["snapshots"]["max_field_absolute_error"],
                 "candidate_snapshot_error":b["snapshots"]["max_field_absolute_error"],
                 "max_coordinate_error":max(a["snapshots"]["max_coordinate_absolute_error"],b["snapshots"]["max_coordinate_absolute_error"]),
                 "max_mass_residual":max(a["history"]["max_stage_mass_residual"],b["history"]["max_stage_mass_residual"]),
                 "accepted_clock":a["history"]["clock"]}
        rows.append(summary)
        print("archived_fsi_window",json.dumps(summary,allow_nan=False),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True);_write_json(args.out,{"schemes":rows,"solver_invocations":0})


if __name__=="__main__":main()
