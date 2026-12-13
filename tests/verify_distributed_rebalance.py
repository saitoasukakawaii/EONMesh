"""Actual refined FSI mesh, weighted MPI migration and independent identity replay."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np

from eonmesh.bundle import build,_hash,_write_json
from eonmesh.partition import export_partition
from eonmesh.quality import _OUTWARD
from verify_distributed_refinement import invoke,independent


def main():
    parser=argparse.ArgumentParser();parser.add_argument("out",type=Path);parser.add_argument("--mpiexec",default="mpiexec")
    a=parser.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    cfg={"version":1,"units":"m","geometry":{"type":"tube","sectors":10,"radial_layers":2,
         "wall_layers":2,"axial_size":.35,"stations":[{"x":0,"radius":1,"thickness":.2},
                                                      {"x":4,"radius":1,"thickness":.2}]}}
    _write_json(root/"recipe.json",cfg);source=root/"mesh";build(root/"recipe.json",source)
    shards=root/"shards";export_partition(source,shards,4)
    refine=root/"refine.json";_write_json(refine,{"edge_policy":"both","max_edges":100})
    refined=root/"refined"
    rec=invoke(a.mpiexec,4,"export",shards,refined,refine,root/"refine.log")
    assert rec["accepted_edges"]>0
    # Explicit synthetic per-cell weights emulate localized high assembly cost.
    # They are not measured solver timings.
    with h5py.File(refined/"mesh.h5","r") as f:
        ids=f["cells/cell_ids"][:];off=f["rank_offsets/cells"][:]
    cost=np.ones(len(ids),dtype=np.int64);cost[:off[1]]=12
    cost_path=root/"costs.h5"
    with h5py.File(cost_path,"w") as f:
        f.attrs["source_hdf5_sha256"]=_hash(refined/"mesh.h5")
        f["cell_ids"]=ids;f["cell_cost"]=cost
    config=root/"rebalance.json";_write_json(config,{"region_weights":{"10":1,"20":1}})
    dest=root/"balanced"
    cmd=[a.mpiexec,"--oversubscribe","-n","4",sys.executable,"-m","eonmesh.distributed_rebalance",
         str(refined),str(dest),"--settings",str(config),"--costs",str(cost_path)]
    process=subprocess.run(cmd,capture_output=True,text=True,timeout=240)
    (root/"rebalance.log").write_text(process.stdout+process.stderr)
    if process.returncode:raise RuntimeError(process.stdout+process.stderr)
    result=json.loads(process.stdout.strip().splitlines()[-1])
    assert result["peak_weight_improved"],result
    with h5py.File(refined/"mesh.h5","r") as old,h5py.File(dest/"mesh.h5","r") as new,\
         h5py.File(refined/"lineage.h5","r") as ol,h5py.File(dest/"lineage.h5","r") as nl:
        old_order=np.argsort(old["cells/cell_ids"][:]);new_order=np.argsort(new["cells/cell_ids"][:])
        for field in ("cell_ids","cells","regions","anatomy"):
            np.testing.assert_array_equal(old["cells/"+field][:][old_order],new["cells/"+field][:][new_order])
        for f in ("node_ids","coordinates"):
            np.testing.assert_array_equal(old["nodes/"+f][:][np.argsort(old["nodes/node_ids"][:])],
                                          new["nodes/"+f][:][np.argsort(new["nodes/node_ids"][:])])
        old_faces=old["faces/physical_faces"][:];new_faces=new["faces/physical_faces"][:]
        np.testing.assert_array_equal(old_faces[np.argsort(old_faces[:,0])],new_faces[np.argsort(new_faces[:,0])])
        np.testing.assert_array_equal(ol["parent_cell_ids"][:][old_order],nl["parent_cell_ids"][:][new_order])
        om=ol["midpoint_edges"][:];nm=nl["midpoint_edges"][:]
        np.testing.assert_array_equal(om[np.argsort(om[:,0])],nm[np.argsort(nm[:,0])])
        ci=new["cells/cell_ids"][:];c=new["cells/cells"][:];r=new["cells/regions"][:]
        co=new["rank_offsets/cells"][:];owner=np.repeat(np.arange(4),np.diff(co))
        node_owner=np.full(result["global_nodes"],4,dtype=int);np.minimum.at(node_owner,c.ravel()-1,np.repeat(owner,4))
        no=new["rank_offsets/nodes"][:];ni=new["nodes/node_ids"][:]
        np.testing.assert_array_equal(node_owner[ni-1],np.repeat(np.arange(4),np.diff(no)))
        face=np.sort(c[:,_OUTWARD].reshape(-1,3),axis=1);order=np.lexsort(face.T[::-1])
        paired=np.all(face[order[:-1]]==face[order[1:]],axis=1);l=order[:-1][paired];rr=order[1:][paired]
        adj=np.tile([0,-1,0],(4*len(ci),1))
        adj[l]=np.column_stack((ci[rr//4],owner[rr//4],r[rr//4]))
        adj[rr]=np.column_stack((ci[l//4],owner[l//4],r[l//4]))
        np.testing.assert_array_equal(new["cells/adjacency"][:],adj.reshape(-1,4,3))
        go=new["rank_offsets/ghosts"][:]
        for rank in range(4):
            flat=adj[4*co[rank]:4*co[rank+1]]
            g=np.unique(flat[(flat[:,1]>=0)&(flat[:,1]!=rank),:2],axis=0)
            np.testing.assert_array_equal(g,np.column_stack((new["ghosts/ghost_ids"][go[rank]:go[rank+1]],
                                                             new["ghosts/ghost_ranks"][go[rank]:go[rank+1]])))
        by_id=np.empty(len(ids)+1,dtype=np.int64);by_id[ids]=cost
        exact=[int(by_id[ci[co[k]:co[k+1]]].sum()) for k in range(4)]
        assert exact==result["load_after"]
    result["independent_mesh_lineage_equal"]=True
    _write_json(root/"summary.json",result)
    print("distributed_rebalance",json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":main()
