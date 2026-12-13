"""Actual MPI multi-round edge negotiation and joint partition selection.

New geometry-only tests. No PDE solver invocation. Independently replay
original edge-star lineage and recompute all selected cut/load metrics.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from eonmesh.bundle import _write_json,_hash
from eonmesh.partition import export_partition
from eonmesh.quality import _OUTWARD
from verify_distributed_hdf5 import fixture
from verify_distributed_refinement import invoke,independent


def assert_rounds(report,limit,cap):
    rows=report["negotiation_rounds"]
    assert len(rows)<=limit
    assert sum(x["accepted"] for x in rows)==report["accepted_edges"]<=cap
    for i,row in enumerate(rows,1):
        assert row["round"]==i and row["accepted"]>0
        assert row["active_before"]-row["active_after"]==row["removed"]
        assert row["removed"]>=row["accepted"]
        if i>1:assert row["active_before"]==rows[i-2]["active_after"]


def balance(mpi,source,dest,config,cost,log):
    args=[mpi,"--oversubscribe","-n","4",sys.executable,"-m","eonmesh.distributed_rebalance",
          str(source),str(dest),"--settings",str(config),"--costs",str(cost)]
    result=subprocess.run(args,capture_output=True,text=True,timeout=180)
    log.write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


def audit_migration(before,after,cost):
    with h5py.File(before/"mesh.h5") as x,h5py.File(after/"mesh.h5") as y,\
         h5py.File(before/"lineage.h5") as lx,h5py.File(after/"lineage.h5") as ly:
        orders=[np.argsort(f["cells/cell_ids"][:]) for f in (x,y)]
        for k in ("cell_ids","cells","regions","anatomy"):
            np.testing.assert_array_equal(x["cells/"+k][:][orders[0]],y["cells/"+k][:][orders[1]])
        for group,fields,id_name in (("nodes",("node_ids","coordinates"),"node_ids"),
                                      ("faces",("physical_faces",),"physical_faces")):
            ids=[f[group+"/"+id_name][:] for f in (x,y)]
            if group=="faces":ids=[a[:,0] for a in ids]
            for k in fields:
                np.testing.assert_array_equal(x[group+"/"+k][:][np.argsort(ids[0])],y[group+"/"+k][:][np.argsort(ids[1])])
        np.testing.assert_array_equal(lx["parent_cell_ids"][:][orders[0]],ly["parent_cell_ids"][:][orders[1]])
        mids=[f["midpoint_edges"][:] for f in (lx,ly)]
        np.testing.assert_array_equal(mids[0][np.argsort(mids[0][:,0])],mids[1][np.argsort(mids[1][:,0])])
        ci=y["cells/cell_ids"][:];cells=y["cells/cells"][:];r=y["cells/regions"][:]
        co=y["rank_offsets/cells"][:];owner=np.repeat(np.arange(4),np.diff(co))
        prev=np.repeat(np.arange(4),np.diff(x["rank_offsets/cells"][:]))
        old_ids=x["cells/cell_ids"][:];old_owner=np.empty(len(ci)+1,int);old_owner[old_ids]=prev
        by_id=np.empty(len(ci)+1,np.int64);by_id[old_ids]=cost
        loads=[int(by_id[ci[co[k]:co[k+1]]].sum()) for k in range(4)]
        faces=np.sort(cells[:,_OUTWARD].reshape(-1,3),axis=1);order=np.lexsort(faces.T[::-1])
        paired=np.all(faces[order[:-1]]==faces[order[1:]],axis=1)
        l=order[:-1][paired];rr=order[1:][paired]
        adj=np.tile([0,-1,0],(4*len(ci),1))
        adj[l]=np.column_stack((ci[rr//4],owner[rr//4],r[rr//4]))
        adj[rr]=np.column_stack((ci[l//4],owner[l//4],r[l//4]))
        np.testing.assert_array_equal(y["cells/adjacency"][:],adj.reshape(-1,4,3))
        return {"loads":loads,"cells":np.diff(co).tolist(),
                "cut_faces":int(np.count_nonzero(owner[l//4]!=owner[rr//4])),
                "migrated_cells":int(np.count_nonzero(owner!=old_owner[ci]))}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("out",type=Path)
    parser.add_argument("--mpiexec",default="mpiexec");a=parser.parse_args()
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=False);assert h5py.get_config().mpi
    mesh=fixture(root/"fsi",0,"fsi")
    rows=[];reference=None;last=None
    for ranks in (1,2,4):
        folder=root/f"p{ranks}";folder.mkdir();shards=folder/"shards";export_partition(mesh,shards,ranks)
        for rounds in (1,64):
            config=folder/f"r{rounds}.json";_write_json(config,{"edge_policy":"interface","max_edges":100000,"max_rounds":rounds})
            dest=folder/f"r{rounds}"
            result=invoke(a.mpiexec,ranks,"export",shards,dest,config,folder/f"r{rounds}.log")
            assert_rounds(result,rounds,100000)
            observed,xyz,cells=independent(mesh,dest,ranks,"interface")
            assert observed["accepted_edges"]==result["accepted_edges"]
            if rounds==1:one=result["accepted_edges"]
            else:
                assert result["accepted_edges"]>one and len(result["negotiation_rounds"])>1
                if reference is None:reference=(xyz,cells)
                else:
                    np.testing.assert_array_equal(xyz,reference[0]);np.testing.assert_array_equal(cells,reference[1])
                if ranks==4:last=dest
            rows.append({"ranks":ranks,"max_rounds":rounds,"accepted_edges":result["accepted_edges"],
                         "rounds":result["negotiation_rounds"],"cells":result["global_cells"],
                         "seconds":result["refinement_seconds"],"cross_rank_edges":result["cross_rank_edges"]})
            _write_json(root/"summary.json",{"refinement":rows})
            print("multiround",json.dumps(rows[-1],allow_nan=False),flush=True)
    folder=root/"p4";shards=folder/"shards";config=folder/"cap.json"
    _write_json(config,{"edge_policy":"interface","max_edges":7,"max_rounds":64})
    cap=invoke(a.mpiexec,4,"export",shards,folder/"cap",config,folder/"cap.log")
    assert_rounds(cap,64,7);assert cap["accepted_edges"]==7
    independent(mesh,folder/"cap",4,"interface")
    assert last is not None
    with h5py.File(last/"mesh.h5") as f:
        ids=f["cells/cell_ids"][:];off=f["rank_offsets/cells"][:]
    costs=np.ones(len(ids),np.int64);costs[:off[1]]=12
    weight=root/"costs.h5"
    with h5py.File(weight,"w") as f:
        f.attrs["source_hdf5_sha256"]=_hash(last/"mesh.h5")
        f["cell_ids"]=ids;f["cell_cost"]=costs
    results={}
    for name,policy in (("balanced",{"max_cut_growth":10.,"max_migration_fraction":1.,
                                    "communication_weight":.01,"migration_weight":.01}),
                        ("fallback",{"max_migration_fraction":0.})):
        path=root/(name+".json");_write_json(path,{"selection":policy})
        dest=root/name;report=balance(a.mpiexec,last,dest,path,weight,root/(name+".log"))
        observed=audit_migration(last,dest,costs);sel=report["selection"]
        assert observed==sel["observed"]==sel["predicted"]
        assert len(sel["candidates"])==6
        if name=="fallback":assert sel["selected"]=="baseline" and report["migrated_cells"]==0
        else:assert sel["selected"]!="baseline" and report["peak_weight_improved"]
        results[name]=sel
        print("joint_partition",json.dumps({"case":name,**sel},allow_nan=False),flush=True)
        _write_json(root/"summary.json",{"refinement":rows,"cap":cap["accepted_edges"],"selection":results})


if __name__=="__main__":main()
