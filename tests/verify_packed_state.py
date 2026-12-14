"""Actual packed->packed FSI state migration (2 to 4 ranks), no rank-file expansion."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from eonmesh.bundle import build,_write_json,_hash
from eonmesh.partition import export_partition,_load
from eonmesh.native_state import read,transfer
from eonmesh import native_state,packed_state,restart_bridge
from eonmesh.restart_bridge import pack
from eonmesh.state_conservation import integrals,compare
from eonmesh.transform import transform,verify
from verify_restart_bridge import configuration,invoke,check_steps,PHYSICS,difference


def mpi(mpi,ranks,module,args,log):
    cmd=[str(mpi),"-n",str(ranks),sys.executable,"-m",module,*map(str,args)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
    log.write_text(p.stdout+p.stderr)
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])


def native(mesh,root,ranks,launcher):
    shards=root/"shards";export_partition(mesh,shards,ranks)
    distributed=root/"distributed"
    mpi(launcher,ranks,"eonmesh.parallel_hdf5",["export",shards,distributed],root/"export.log")
    packed=root/"packed"
    result=mpi(launcher,ranks,"eonmesh.native_partition",["export",distributed,packed],root/"pack.log")
    assert result==mpi(launcher,ranks,"eonmesh.native_partition",["check",distributed,packed],root/"check.log")
    assert not list(packed.glob("rank_*.h5"))
    return packed


def prepare(root,launcher):
    root.mkdir(parents=True,exist_ok=False)
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":{"type":"tube",
        "sectors":10,"radial_layers":3,"wall_layers":2,"axial_size":.55,
        "stations":[{"x":0,"radius":1,"thickness":.2},{"x":3,"radius":1,"thickness":.2}]}})
    source=root/"mesh";build(root/"recipe.json",source)
    p,t,r,a,tags,_=_load(source);face=a.neighbors>=0
    marked=np.unique(np.r_[a.owners[face],a.neighbors[face]])
    derived=root/"derived"
    rec=transform(source,derived,"refine",{"edge_policy":"interface","parts":4,"max_edges":16},
        {"source_manifest_sha256":_hash(source/"manifest.json"),"marked_cell_ids":(marked+1).tolist()})
    assert rec["operations"] and verify(source,derived)==rec
    for name,mesh,ranks in (("old",source,2),("new",derived/"mesh",4)):
        folder=root/name;folder.mkdir()
        native(mesh,folder,ranks,launcher)


def packed_hash_calls(mock,root):
    return sum(Path(call.args[0])==root/"partition.h5" for call in mock.call_args_list)


def solve(root,exe,launcher):
    mesh=root/"mesh";derived=root/"derived";target=derived/"mesh"
    old=root/"old"/"packed";new=root/"new"/"packed"
    cfg=configuration(mesh,"generalized_alpha");cfg["fsi"]["steps"]=6
    old_case=root/"old.json";_write_json(old_case,cfg)
    cfg=configuration(target,"generalized_alpha");cfg["fsi"]["steps"]=6
    new_case=root/"new.json";_write_json(new_case,cfg)
    initial=root/"initial";native_cfg={"scheme":"generalized_alpha"}
    log=invoke(exe,launcher,root,"partial",["-case",old_case,"-partition",old,
          "-output",root/"partial.vtu","-checkpoint",initial,"-fsi_transfer_export","-stop_after",3],2)
    check_steps(log,[1,2,3])
    with patch.object(packed_state,"_hash",wraps=_hash) as shared, patch.object(native_state,"_hash",wraps=_hash) as native_hash:
        data,fields,audit=read(mesh,old,initial,native_cfg)
    source_hashes=packed_hash_calls(shared,old)+packed_hash_calls(native_hash,old)
    assert source_hashes==2,source_hashes
    assert audit["checkpoint"]["step"]==3 and audit["checkpoint"]["ranks"]==2
    neutral=root/"neutral";transfer(mesh,derived,old,initial,native_cfg,neutral)
    before=integrals(*data[:3],fields["physical"],fields["solid_displacement"],**PHYSICS)
    with np.load(neutral/"reference-state.npz",allow_pickle=False) as q:
        after=integrals(q["points"],q["cells"],q["regions"],q["physical"],q["solid_displacement"],**PHYSICS)
    conservation=compare(before,after)
    package=root/"import"
    with patch.object(packed_state,"_hash",wraps=_hash) as shared, patch.object(restart_bridge,"_hash",wraps=_hash) as bridge_hash:
        pack(target,neutral,new,package)
    target_hashes=packed_hash_calls(shared,new)+packed_hash_calls(bridge_hash,new)
    assert target_hashes==3,target_hashes
    direct=root/"direct";step4=root/"step4";resumed=root/"resumed"
    log=invoke(exe,launcher,root,"continue",["-case",new_case,"-partition",new,"-output",root/"continue.vtu",
          "-checkpoint",direct,"-fsi_transfer_export","-fsi_import_state",package],4)
    check_steps(log,[4,5,6])
    log=invoke(exe,launcher,root,"step4",["-case",new_case,"-partition",new,"-output",root/"step4.vtu",
          "-checkpoint",step4,"-fsi_transfer_export","-fsi_import_state",package,"-stop_after",4],4)
    check_steps(log,[4])
    log=invoke(exe,launcher,root,"resume",["-case",new_case,"-partition",new,"-output",root/"resume.vtu",
          "-checkpoint",resumed,"-fsi_transfer_export","-restart",step4],4)
    check_steps(log,[5,6])
    _,a,ra=read(target,new,direct,native_cfg);_,b,rb=read(target,new,resumed,native_cfg)
    error=difference(a,b);assert error<2e-8
    assert ra["checkpoint"]["step"]==rb["checkpoint"]["step"]==6
    assert ra["checkpoint"]["ranks"]==rb["checkpoint"]["ranks"]==4
    assert not list(old.glob("rank_*.h5")) and not list(new.glob("rank_*.h5"))
    result={"source_ranks":2,"target_ranks":4,"source_cells":len(data[1]),"target_cells":ra["source_cells"],
        "start_step":3,"final_step":6,"native_restart_max_error":error,
        "conservation":conservation,"packed_source_and_target":True,
        "source_full_partition_hash_reads":source_hashes,"target_full_partition_hash_reads":target_hashes}
    _write_json(root/"summary.json",result)
    print("packed_state",json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","solve"]);p.add_argument("root",type=Path)
    p.add_argument("--mpiexec",default="mpiexec");p.add_argument("--solver",type=Path)
    a=p.parse_args()
    if a.action=="prepare":prepare(a.root.resolve(),a.mpiexec)
    else:solve(a.root.resolve(),a.solver.resolve(),Path(a.mpiexec).resolve())
