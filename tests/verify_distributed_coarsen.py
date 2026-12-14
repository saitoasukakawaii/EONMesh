"""Actual MPI partial/full inverse and independent replay."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np
from eonmesh.bundle import _hash,_write_json
from eonmesh.partition import export_partition
from verify_distributed_hdf5 import fixture
from verify_distributed_refinement import invoke,independent


def call(mpi,action,shards,refined,dest,cfg,log,fail=None):
    cmd=[mpi,"--oversubscribe","-n","4",sys.executable,"-m","eonmesh.distributed_coarsen",
         action,str(shards),str(refined),str(dest),"--settings",str(cfg)]
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=240)
    log.write_text(result.stdout+result.stderr)
    if fail:
        assert result.returncode and fail in result.stdout+result.stderr
        assert not dest.exists()
        return
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


def main():
    parser=argparse.ArgumentParser();parser.add_argument("out",type=Path)
    parser.add_argument("--mpiexec",default="mpiexec");a=parser.parse_args()
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    mesh=fixture(root/"fsi",0,"fsi");shards=root/"shards";export_partition(mesh,shards,4)
    config=root/"refine.json";_write_json(config,{"edge_policy":"interface","max_edges":100000,"max_rounds":16})
    refined=root/"refined"
    original=invoke(a.mpiexec,4,"export",shards,refined,config,root/"refine.log")
    assert original["accepted_edges"]>2 and original["cross_rank_edges"]>0
    with h5py.File(refined/"lineage.h5") as f:mids=f["midpoint_edges"][:]
    mids=mids[np.argsort(mids[:,0])];remove=mids[::2,0].tolist()
    want={tuple(row[1:]) for row in mids[1::2]}
    identity=_hash(refined/"refinement.json");results={}
    for name,selection in (("partial",{"remove_midpoint_ids":remove}),("full",{"remove_all":True})):
        cfg=root/(name+".json");_write_json(cfg,{"source_refinement_sha256":identity,**selection})
        dest=root/name
        report=call(a.mpiexec,"export",shards,refined,dest,cfg,root/(name+".log"))
        assert report==call(a.mpiexec,"check",shards,refined,dest,cfg,root/(name+"-check.log"))
        observed,_,_=independent(mesh,dest,4,"interface")
        assert observed["accepted_edges"]==report["accepted_edges"]
        with h5py.File(dest/"lineage.h5") as f:actual={tuple(row[1:]) for row in f["midpoint_edges"][:]}
        if name=="full":
            assert not actual and report["full_original_restored"]
            assert report["global_cells"]==report["input_cells"]
            assert report["global_nodes"]==report["input_nodes"]
        else:
            assert actual==want and report["removed_edges"]==len(remove)
            assert original["global_cells"]>report["global_cells"]>report["input_cells"]
        row={**observed,"removed_edges":report["removed_edges"],"refined_cells":original["global_cells"],
             "full_original_restored":report["full_original_restored"],"seconds":report["coarsening_seconds"]}
        results[name]=row;print("coarsening",json.dumps({"case":name,**row},allow_nan=False),flush=True)
    bad=root/"bad.json";_write_json(bad,{"source_refinement_sha256":identity,"remove_midpoint_ids":[1]})
    call(a.mpiexec,"export",shards,refined,root/"bad",bad,root/"bad.log",fail="not an inserted midpoint")
    _write_json(root/"summary.json",{"results":results,"invalid_midpoint_rejected":True})


if __name__=="__main__":main()
