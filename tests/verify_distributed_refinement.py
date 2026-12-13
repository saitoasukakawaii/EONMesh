"""Actual MPI distributed mutation and independent serial lineage replay."""
import argparse
from itertools import combinations
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from eonmesh.bundle import _write_json
from eonmesh.partition import _load,export_partition,partition_cells
from eonmesh.quality import analyze,_OUTWARD
from verify_distributed_hdf5 import fixture


def invoke(mpi,parts,action,source,destination,settings,log):
    cmd=[mpi,"--oversubscribe","-n",str(parts),sys.executable,"-m",
         "eonmesh.distributed_refine",action,str(source),str(destination),"--settings",str(settings)]
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=240)
    log.write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


def independent(source,output,parts,policy):
    p,t,r,a,tags,_=_load(source)
    original_owner=partition_cells(p,t,parts)
    with h5py.File(output/"mesh.h5","r") as f,h5py.File(output/"lineage.h5","r") as h:
        ci=f["cells/cell_ids"][:];ni=f["nodes/node_ids"][:]
        co=f["rank_offsets/cells"][:];no=f["rank_offsets/nodes"][:];go=f["rank_offsets/ghosts"][:]
        owners=np.repeat(np.arange(parts),np.diff(co))
        node_owner=np.repeat(np.arange(parts),np.diff(no))
        cells=f["cells/cells"][:];regions=f["cells/regions"][:]
        points=f["nodes/coordinates"][:]
        adjacency=f["cells/adjacency"][:]
        physical=f["faces/physical_faces"][:]
        parent=h["parent_cell_ids"][:]
        mids=h["midpoint_edges"][:]
        np.testing.assert_array_equal(np.sort(ci),np.arange(1,len(ci)+1))
        np.testing.assert_array_equal(np.sort(ni),np.arange(1,len(ni)+1))
        np.testing.assert_array_equal(h["parent_cell_ids_offsets"][:],co)
        xyz=points[np.argsort(ni)]
        np.testing.assert_array_equal(xyz[:len(p)],p)
        np.testing.assert_array_equal(np.sort(mids[:,0]),np.arange(len(p)+1,len(xyz)+1))
        np.testing.assert_array_equal(regions,r[parent-1])
        np.testing.assert_array_equal(owners,original_owner[parent-1])
        ext={tuple(sorted(e)) for face in a.faces[a.neighbors<0]+1 for e in combinations(face,2)}
        inter={tuple(sorted(e)) for face in a.faces[a.neighbors>=0]+1 for e in combinations(face,2)}
        used={};edge_mid={};cross=0;interface_count=0
        for mid,u,v in mids.tolist():
            edge=(u,v)
            assert edge not in ext and u<v
            if policy=="interface":assert edge in inter
            if policy=="interior":assert edge not in inter
            interface_count+=edge in inter
            np.testing.assert_array_equal(xyz[mid-1],.5*p[u-1]+.5*p[v-1])
            inc=np.flatnonzero(np.isin(t+1,[u,v]).sum(axis=1)==2)
            assert len(inc) and not set(inc)&used.keys()
            cross+=len(np.unique(original_owner[inc]))>1
            for i in inc:used[int(i)]=(u,v,mid)
            edge_mid[edge]=mid
        # Independent replay: exact two children for every incident parent.
        expected=[]
        for i,row in enumerate(t+1):
            if i not in used:
                expected.append((i+1,*sorted(row)))
                continue
            u,v,mid=used[i]
            expected.append((i+1,*sorted(mid if k==v else k for k in row)))
            expected.append((i+1,*sorted(mid if k==u else k for k in row)))
        assert sorted(expected)==sorted((int(i),*sorted(row)) for i,row in zip(parent,cells))
        # Independent global geometry, face incidence and ownership reconstruction.
        q=analyze(xyz,cells-1,regions)
        np.testing.assert_allclose(np.bincount(parent-1,weights=q.volumes,minlength=len(t)),a.volumes,rtol=1e-12,atol=0)
        want=np.full(len(xyz),parts,dtype=int)
        np.minimum.at(want,cells.ravel()-1,np.repeat(owners,4))
        np.testing.assert_array_equal(node_owner,want[ni-1])
        flat=cells[:,_OUTWARD].reshape(-1,3);key=np.sort(flat,axis=1)
        order=np.lexsort(key.T[::-1]);equal=np.all(key[order[:-1]]==key[order[1:]],axis=1)
        l=order[:-1][equal];rr=order[1:][equal]
        adj=np.tile([0,-1,0],(len(flat),1))
        adj[l]=np.column_stack((ci[rr//4],owners[rr//4],regions[rr//4]))
        adj[rr]=np.column_stack((ci[l//4],owners[l//4],regions[l//4]))
        np.testing.assert_array_equal(adjacency,adj.reshape(-1,4,3))
        for rank in range(parts):
            v=adj[4*co[rank]:4*co[rank+1]]
            ghost=np.unique(v[(v[:,1]>=0)&(v[:,1]!=rank),:2],axis=0)
            actual=np.column_stack((f["ghosts/ghost_ids"][go[rank]:go[rank+1]],f["ghosts/ghost_ranks"][go[rank]:go[rank+1]]))
            np.testing.assert_array_equal(ghost,actual)
        expected_faces={}
        for face,tag,neighbor in zip(a.faces+1,tags,a.neighbors):
            matches=[(e,edge_mid[e]) for e in combinations(sorted(face),2) if e in edge_mid]
            assert len(matches)<=1
            if not matches:expected_faces[tuple(sorted(face))]=int(tag)
            else:
                assert neighbor>=0
                (u,v),mid=matches[0]
                expected_faces[tuple(sorted(mid if k==u else k for k in face))]=int(tag)
                expected_faces[tuple(sorted(mid if k==v else k for k in face))]=int(tag)
        actual_faces={tuple(sorted(row[1:4])):int(row[4]) for row in physical}
        assert actual_faces==expected_faces
        np.testing.assert_array_equal(np.sort(physical[:,0]),np.arange(1,len(physical)+1))
        # Compare adjacency and orientation to a fresh global analyze, not
        # merely equality of the face node tuples.
        def winding(f):
            x,y,z=f
            return (x>y)^(y>z)^(x>z)
        fresh={tuple(sorted(f+1)):(int(ci[i]),int(ci[j]) if j>=0 else 0,int(regions[i]),winding(f))
               for f,i,j in zip(q.faces,q.owners,q.neighbors)}
        for row in physical:
            _,x,y,z,tag,other,owner,neighbor,region=map(int,row)
            assert fresh[tuple(sorted((x,y,z)))]==(owner,neighbor,region,winding((x,y,z)))
        # IDs vary with rank-prefix allocation. Compare geometric connectivity
        # after canonical coordinate renumbering for uncapped fixtures.
        order=np.lexsort(xyz.T[::-1]);renumber=np.empty(len(xyz),dtype=np.int64);renumber[order]=np.arange(len(xyz))
        canonical=np.column_stack((regions,np.sort(renumber[cells-1],axis=1)))
        canonical=canonical[np.lexsort(canonical.T[::-1])]
        return {"input_cells":len(t),"output_cells":len(cells),"output_nodes":len(xyz),
                "accepted_edges":len(mids),"cross_rank_edges":cross,"interface_edges":interface_count,
                "exact_lineage_replay":True},xyz[order],canonical


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("out",type=Path)
    ap.add_argument("--mpiexec",default="mpiexec")
    a=ap.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    assert h5py.get_config().mpi
    source=fixture(root/"fsi",0,"fsi")
    settings=root/"settings.json";_write_json(settings,{"edge_policy":"interface","max_edges":100000,"min_quality":.01})
    records=[];reference=None
    for parts in (1,2,4):
        folder=root/f"p{parts}";folder.mkdir()
        shards=folder/"shards";output=folder/"refined"
        export_partition(source,shards,parts)
        report=invoke(a.mpiexec,parts,"export",shards,output,settings,folder/"export.log")
        check=invoke(a.mpiexec,parts,"check",shards,output,settings,folder/"check.log")
        assert report==check
        observed,xyz,canonical=independent(source,output,parts,"interface")
        assert observed["accepted_edges"]==report["accepted_edges"]>0
        assert observed["cross_rank_edges"]==report["cross_rank_edges"]
        if parts==1:reference=(xyz,canonical)
        else:
            np.testing.assert_array_equal(xyz,reference[0])
            np.testing.assert_array_equal(canonical,reference[1])
        if parts==4:assert observed["cross_rank_edges"]>0
        row={"case":"fsi-interface",**observed,"ranks":parts,"seconds":report["refinement_seconds"],
             "regional_volumes":report["regional_volumes"],"min_quality":report["min_quality"]}
        records.append(row);_write_json(root/"summary.json",{"records":records})
        print("distributed_refine",json.dumps(row,allow_nan=False),flush=True)
    source=fixture(root/"cube",18,"cube")
    folder=root/"cube-run";folder.mkdir();shards=folder/"shards";output=folder/"refined"
    export_partition(source,shards,4)
    settings=root/"cube-settings.json";_write_json(settings,{"edge_policy":"interior","max_edges":2000,"min_quality":.01})
    report=invoke(a.mpiexec,4,"export",shards,output,settings,folder/"export.log")
    observed,_,_=independent(source,output,4,"interior")
    assert observed["accepted_edges"]==report["accepted_edges"]>0
    row={"case":"cube-interior",**observed,"ranks":4,"seconds":report["refinement_seconds"],
         "regional_volumes":report["regional_volumes"],"min_quality":report["min_quality"]}
    records.append(row);_write_json(root/"summary.json",{"records":records})
    print("distributed_refine",json.dumps(row,allow_nan=False),flush=True)


if __name__=="__main__":main()
