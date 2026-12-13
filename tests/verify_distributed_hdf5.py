"""Run actual MPI HDF5 exports and compare with an independent serial reference."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import meshio

from benchmark_large_mesh import grid
from eonmesh.bundle import build,check,_hash,_write_json
from eonmesh.partition import export_partition,_load,partition_cells
from eonmesh.quality import analyze,_OUTWARD


def fixture(root,n,kind):
    root.mkdir()
    if kind=="fsi":
        recipe={"version":1,"units":"m","geometry":{"type":"tube","sectors":12,
           "radial_layers":3,"wall_layers":2,"axial_size":.25,
           "stations":[{"x":0,"radius":1,"thickness":.2},{"x":4,"radius":1,"thickness":.2}]}}
    else:
        p,t=grid(n);r=np.full(len(t),10);a=analyze(p,t,r)
        np.savez(root/"cube.npz",format=np.array(1),points=p,cells=t,regions=r,
                 exterior_faces=a.faces,exterior_tags=np.full(len(a.faces),3))
        recipe={"version":1,"units":"m","geometry":{"type":"tet_mesh","path":"cube.npz"}}
    _write_json(root/"recipe.json",recipe)
    build(root/"recipe.json",root/"mesh")
    return root/"mesh"


def serial_compare(source,output,parts):
    p,t,r,a,tags,anatomy=_load(source)
    owners=partition_cells(p,t,parts)
    # Independent serial reference: use tuple lexsort, not distributed hash routing.
    flat=t[:,_OUTWARD].reshape(-1,3)
    key=np.sort(flat,axis=1)
    order=np.lexsort(key.T[::-1])
    equal=np.all(key[order[:-1]]==key[order[1:]],axis=1)
    l=order[:-1][equal];rr=order[1:][equal]
    reference=np.tile([0,-1,0],(4*len(t),1))
    reference[l]=np.column_stack((rr//4+1,owners[rr//4],r[rr//4]))
    reference[rr]=np.column_stack((l//4+1,owners[l//4],r[l//4]))
    node_owners=np.full(len(p),parts)
    np.minimum.at(node_owners,t.ravel(),np.repeat(owners,4))
    expected_faces=np.column_stack((np.arange(1,len(a.faces)+1),a.faces+1,tags,
                  np.where(a.neighbors>=0,13,0),a.owners+1,a.neighbors+1,r[a.owners]))
    with h5py.File(output/"mesh.h5","r") as f:
        assert f.attrs["schema"]=="eonmesh.distributed-tet4"
        ci=f["cells/cell_ids"][:]-1;ni=f["nodes/node_ids"][:]-1
        np.testing.assert_array_equal(np.sort(ci),np.arange(len(t)))
        np.testing.assert_array_equal(np.sort(ni),np.arange(len(p)))
        np.testing.assert_array_equal(f["cells/cells"][:],t[ci]+1)
        np.testing.assert_array_equal(f["cells/regions"][:],r[ci])
        np.testing.assert_array_equal(f["nodes/coordinates"][:],p[ni])
        np.testing.assert_array_equal(f["cells/adjacency"][:],reference.reshape(-1,4,3)[ci])
        face=f["faces/physical_faces"][:]
        np.testing.assert_array_equal(face[np.argsort(face[:,0])],expected_faces)
        np.testing.assert_array_equal(f["cells/anatomy"][:],np.zeros(len(t)) if anatomy is None else anatomy[ci])
        co=f["rank_offsets/cells"][:];no=f["rank_offsets/nodes"][:];go=f["rank_offsets/ghosts"][:]
        for rank in range(parts):
            c=ci[co[rank]:co[rank+1]];n=ni[no[rank]:no[rank+1]]
            np.testing.assert_array_equal(c,np.flatnonzero(owners==rank))
            np.testing.assert_array_equal(n,np.flatnonzero(node_owners==rank))
            local=reference.reshape(-1,4,3)[c].reshape(-1,3)
            ghosts=np.unique(local[(local[:,1]>=0)&(local[:,1]!=rank),:2],axis=0)
            actual=np.column_stack((f["ghosts/ghost_ids"][go[rank]:go[rank+1]],
                                   f["ghosts/ghost_ranks"][go[rank]:go[rank+1]]))
            np.testing.assert_array_equal(actual,ghosts)
    return {"cells":len(t),"points":len(p),"physical_faces":len(a.faces),
            "material_interface_faces":int(np.count_nonzero(a.neighbors>=0)),
            "serial_exact":True}


def command(mpi,parts,action,source,dest,log,fail=None):
    args=[mpi,"--oversubscribe","-n",str(parts),sys.executable,"-m",
          "eonmesh.parallel_hdf5",action,str(source),str(dest)]
    run=subprocess.run(args,capture_output=True,text=True,timeout=300)
    log.write_text(run.stdout+run.stderr)
    if fail is not None:
        if run.returncode==0 or fail not in run.stdout+run.stderr:
            raise RuntimeError("expected collective rejection: "+run.stdout+run.stderr)
        return
    if run.returncode:
        raise RuntimeError(run.stdout+run.stderr)
    return json.loads(run.stdout.strip().splitlines()[-1])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("out",type=Path)
    ap.add_argument("--mpiexec",default="mpiexec");ap.add_argument("--large-grid",type=int,default=56)
    a=ap.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    assert h5py.get_config().mpi,"parallel HDF5 required"
    records=[]
    for name,kind,n,parts_list in (("fsi","fsi",0,(1,2,4)),("large","cube",a.large_grid,(4,))):
        mesh=fixture(root/name,n,kind)
        for parts in parts_list:
            folder=root/name/f"p{parts}";folder.mkdir()
            shards=folder/"shards";output=folder/"distributed"
            export_partition(mesh,shards,parts,workers=min(parts,4))
            report=command(a.mpiexec,parts,"export",shards,output,folder/"export.log")
            verified=command(a.mpiexec,parts,"check",shards,output,folder/"check.log")
            assert report==verified
            independent=serial_compare(mesh,output,parts)
            assert report["global_cells"]==independent["cells"]
            assert report["global_nodes"]==independent["points"]
            assert report["global_physical_faces"]==independent["physical_faces"]
            result={"case":name,**independent,**report}
            records.append(result)
            _write_json(root/"summary.json",{"records":records})
            print("distributed",json.dumps(result,allow_nan=False),flush=True)
            if name=="fsi" and parts==4:
                # Forge one rank shard plus its digest. The other owned cell
                # must catch altered ghost region or connectivity.
                receipt=folder/"shards"/"partition.json"
                spec=json.loads(receipt.read_text())
                for rank in range(parts):
                    filename=f"rank-{rank:04d}-volume.vtu";path=shards/filename
                    m=meshio.read(path);g=np.flatnonzero(m.cell_data["vtkGhostType"][0])
                    if len(g):break
                else:raise AssertionError("fixture has no ghosts")
                idx=g[0];m.cell_data["RegionID"][0][idx]=30-int(m.cell_data["RegionID"][0][idx])
                meshio.write(path,m);spec["sha256"][filename]=_hash(path);_write_json(receipt,spec)
                bad=folder/"must-not-publish"
                command(a.mpiexec,parts,"export",shards,bad,folder/"negative.log",fail="ghost connectivity, region or owner differs")
                assert not bad.exists()
    print("Distributed topology and collective HDF5 exact reference comparisons passed.",flush=True)


if __name__=="__main__":main()
