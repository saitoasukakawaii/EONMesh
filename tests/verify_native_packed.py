"""Actual distributed refinement -> packed native arrays -> EONSim solve.

The test-only serial oracle reconstructs global incidences and compares
all native arrays. Legacy slices are materialized solely to isolate the
packed-reader storage change from numerical differences in partitioning.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import h5py
import meshio

from eonmesh.bundle import build,check,_hash,_write_json
from eonmesh.partition import export_partition
from eonmesh.quality import analyze


def execute(args,log,fail=None):
    result=subprocess.run(list(map(str,args)),capture_output=True,text=True,timeout=240)
    text=result.stdout+result.stderr;log.write_text(text)
    if fail:
        if not result.returncode or fail not in text:raise RuntimeError("expected rejection: "+text[-4000:])
        return text
    if result.returncode:raise RuntimeError(text[-8000:])
    return text


def mpi(mpiexec,parts,module,args,log):
    text=execute([mpiexec,"-n",parts,sys.executable,"-m",module,*args],log)
    return json.loads(text.strip().splitlines()[-1])


def oracle(distributed,packed,legacy,target):
    with h5py.File(distributed/"mesh.h5","r") as f,h5py.File(packed/"partition.h5","r") as g:
        n=f["nodes/node_ids"][:];p=f["nodes/coordinates"][:][np.argsort(n)]
        cid=f["cells/cell_ids"][:];c=f["cells/cells"][:]
        r=f["cells/regions"][:];physical=f["faces/physical_faces"][:]
        no=f["rank_offsets/nodes"][:];co=f["rank_offsets/cells"][:];fo=f["rank_offsets/faces"][:]
        ranks=len(no)-1
        np.testing.assert_array_equal(g["schema"][:],[1,ranks])
        owners=np.repeat(np.arange(ranks),np.diff(no))
        # Owner-order algebra IDs, independent of geometry's global IDs.
        owner=np.empty(len(n)+1,dtype=np.int64);owner[n]=owners
        algebra=np.empty(len(n)+1,dtype=np.int64);algebra[n]=np.arange(len(n))
        region=[set() for _ in range(len(n)+1)]
        boundary=[set() for _ in range(len(n)+1)]
        adjacency=[set() for _ in range(len(n)+1)]
        for tet,tag in zip(c,r):
            for node in tet:
                region[node].add(int(tag));adjacency[node].update(algebra[tet].tolist())
        for face in physical:
            if face[7]==0:
                for node in face[1:4]:boundary[node].add(int(face[4]))
        legacy.mkdir()
        shutil.copyfile(packed/"manifest.yaml",legacy/"manifest.yaml")
        def csr(ids,table):
            rows=[sorted(table[node]) for node in ids]
            return np.r_[0,np.cumsum([len(v) for v in rows])],np.array([x for row in rows for x in row],dtype=np.int64)
        fingerprints=[]
        for rank in range(ranks):
            arrays={}
            for name in g["data"].keys():
                off=g["offsets"][name][:]
                arrays[name]=g["data"][name][off[rank]:off[rank+1]]
            local_cells=c[co[rank]:co[rank+1]]
            needed=np.unique(local_cells)
            ordered=np.r_[needed[owner[needed]==rank],needed[owner[needed]!=rank]]
            local_owner=owner[ordered];owned=int(no[rank+1]-no[rank])
            np.testing.assert_array_equal(arrays["meta"],[2,rank,ranks,owned,no[rank],len(n),len(c)])
            np.testing.assert_array_equal(arrays["node_ids"],ordered)
            np.testing.assert_array_equal(arrays["coordinates"].reshape(-1,3),p[ordered-1])
            np.testing.assert_array_equal(arrays["owners"],local_owner)
            np.testing.assert_array_equal(arrays["algebra_ids"],algebra[ordered])
            np.testing.assert_array_equal(arrays["cell_ids"],cid[co[rank]:co[rank+1]])
            np.testing.assert_array_equal(ordered[arrays["cell_nodes"].reshape(-1,4)],local_cells)
            np.testing.assert_array_equal(arrays["cell_tags"],r[co[rank]:co[rank+1]])
            faces=physical[fo[rank]:fo[rank+1]];faces=faces[faces[:,7]==0]
            np.testing.assert_array_equal(arrays["face_ids"],faces[:,0])
            np.testing.assert_array_equal(ordered[arrays["face_nodes"].reshape(-1,3)],faces[:,1:4])
            np.testing.assert_array_equal(arrays["face_tags"],faces[:,4])
            for label,ids,table in (("boundary",ordered,boundary),("region",ordered,region),("row",ordered[:owned],adjacency)):
                offsets,values=csr(ids,table)
                np.testing.assert_array_equal(arrays[label+"_offsets"],offsets)
                np.testing.assert_array_equal(arrays[label+("_columns" if label=="row" else "_tags")],values)
            fingerprints.append(int(arrays["fingerprint"][0]))
            with h5py.File(legacy/f"rank_{rank}.h5","w") as out:
                for k,v in arrays.items():out[k]=v
        assert len(set(fingerprints))==1
        # Serial test oracle only: reconstruct a separate normal mesh bundle
        # for the case paths and an independent geometry check, not for the
        # packed partition producer or solver partition loading.
        ix=np.argsort(cid);t=c[ix]-1;regions=r[ix]
        a=analyze(p,t,regions)
        ext=physical[physical[:,7]==0]
        target.mkdir()
        np.savez(target/"tet.npz",format=np.array(1),points=p,cells=t,regions=regions,
                 exterior_faces=ext[:,1:4]-1,exterior_tags=ext[:,4])
        _write_json(target/"recipe.json",{"version":1,"units":"m","geometry":{"type":"tet_mesh","path":"tet.npz"}})
        q=build(target/"recipe.json",target/"mesh")
        assert q["tetrahedra"]==len(t)
        return {"global_nodes":len(n),"global_cells":len(c),"ranks":ranks,
                "fingerprint":str(fingerprints[0]),"independent_native_arrays_equal":True}


def prepare(root,mpiexec):
    root.mkdir(parents=True,exist_ok=False)
    # New small tube; does not repeat an already verified PDE case.
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":{"type":"tube","sectors":10,
        "radial_layers":2,"wall_layers":2,"axial_size":.5,
        "stations":[{"x":0,"radius":1,"thickness":.2},{"x":2.6,"radius":1,"thickness":.2}]}})
    mesh=root/"original";build(root/"recipe.json",mesh)
    shards=root/"shards";export_partition(mesh,shards,4)
    settings=root/"refine.json";_write_json(settings,{"edge_policy":"both","max_edges":100})
    refined=root/"refined"
    rec=mpi(mpiexec,4,"eonmesh.distributed_refine",["export",shards,refined,"--settings",settings],root/"refine.log")
    assert rec["accepted_edges"]>0
    packed=root/"packed"
    result=mpi(mpiexec,4,"eonmesh.native_partition",["export",refined,packed],root/"packed.log")
    assert result==mpi(mpiexec,4,"eonmesh.native_partition",["check",refined,packed],root/"check.log")
    independent=oracle(refined,packed,root/"legacy",root/"target")
    assert independent["global_cells"]==result["global_cells"]
    report={**independent,"accepted_edges":rec["accepted_edges"],"cross_rank_edges":rec["cross_rank_edges"],
            "packed_bytes":(packed/"partition.h5").stat().st_size}
    _write_json(root/"summary.json",report)
    print("native_pack",json.dumps(report,allow_nan=False),flush=True)


def field(path):
    mesh=meshio.read(path)
    ids=mesh.point_data["GlobalNodeID"] if "GlobalNodeID" in mesh.point_data else np.lexsort(mesh.points.T[::-1])
    # The identical native rank layout must yield identical ordering and fields.
    return mesh


def solve(root,exe,mpiexec):
    mesh=root/"target"/"mesh";cfg=json.loads((mesh/"eonsim.json").read_text())
    cfg["mesh"]=str(mesh/"fluid.msh");cfg["output"]="solution.vtu"
    f=cfg["fsi"];f["domains"]["solid_mesh"]=str(mesh/"solid.msh")
    f.update(material="neo_hookean",density=1,viscosity=1,solid_density=1,
             young=100,poisson=.3,dt=.002,steps=4,pressure=0,output_interval=1,
             stabilization_tau=.05,inlet={"tag":1,"ramp_time":.006,
               "flow_rate":{"profile":"circle","axis":0,"center":[0,0,0],"radius":1,
                            "mean":.01,"amplitude":.005,"period":.04}})
    cfg["time"]={"scheme":"generalized_alpha"}
    cfg["solver"]={"relative_tolerance":1e-11,"absolute_tolerance":1e-13,"maximum_iterations":30}
    case=root/"case.json";_write_json(case,cfg)
    for name in ("packed","legacy"):
        text=execute([mpiexec,"-n",4,exe,"-case",case,"-partition",root/name,
                      "-output",root/(name+".vtu"),"-checkpoint",root/(name+"-checkpoint")],root/(name+"-solve.log"))
        assert text.count("status=success")==1,text[-3000:]
    # Native checkpoint comparison: same layout and fingerprint. Compare
    # every state array, including reduced and generalized-alpha histories.
    def generation(root):
        return root/(root/"current").read_text().split()[1]
    a=generation(root/"packed-checkpoint");b=generation(root/"legacy-checkpoint")
    worst=0.
    for rank in range(4):
        with h5py.File(a/f"state_rank{rank}.h5","r") as x,h5py.File(b/f"state_rank{rank}.h5","r") as y:
            assert set(x.keys())==set(y.keys())
            for name in x:
                u,v=x[name][:],y[name][:]
                if u.dtype.kind in "iu":np.testing.assert_array_equal(u,v)
                else:
                    if len(u):worst=max(worst,float(np.max(np.abs(u-v))))
                    np.testing.assert_allclose(u,v,rtol=0,atol=2e-10)
    bad=root/"bad-packed";shutil.copytree(root/"packed",bad)
    with h5py.File(bad/"partition.h5","r+") as h:
        h["offsets/node_ids"][1]=-1
    text=execute([mpiexec,"-n",4,exe,"-case",case,"-partition",bad,"-output",root/"bad.vtu"],
                 root/"bad.log",fail="Invalid packed partition offsets")
    assert not (root/"bad.vtu").exists()
    summary=json.loads((root/"summary.json").read_text())
    summary.update(native_checkpoint_max_error=worst,malformed_offset_rejected=True,actual_steps=4)
    _write_json(root/"summary.json",summary)
    print("native_pack_solve",json.dumps(summary,allow_nan=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","solve"]);parser.add_argument("root",type=Path)
    parser.add_argument("--mpiexec",default="mpiexec");parser.add_argument("--solver",type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.action=="prepare":prepare(root,args.mpiexec)
    else:solve(root,args.solver.resolve(),args.mpiexec)
