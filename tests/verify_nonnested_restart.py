"""Real nonnested interior relocation and solver-mediated continuation.

Uses the same proven native FSI configuration as the nested bridge. No
reuse of a synthetic checkpoint in this physical qualification.
"""
import argparse
from pathlib import Path

import numpy as np

from eonmesh import bundle, nonnested_restart as nr
from eonmesh.domains import split
from eonmesh.native_state import read
from eonmesh.partition import _load
from eonmesh.quality import analyze
from tests.verify_restart_bridge import prep, solve, check_steps, difference


def relocate(source, root):
    p,t,r,a,tags,_=_load(source)
    q=p.copy()
    moved=[]
    for d in split(p,t,r,a,tags):
        ids=np.setdiff1d(np.arange(len(d.points)),np.unique(d.faces))
        if not len(ids):
            raise AssertionError("fixture requires material interior nodes")
        i=int(d.global_ids[ids[0]])
        incident=t[np.any(t==i,axis=1)]
        neighbors=np.setdiff1d(np.unique(incident),[i])
        h=float(np.min(np.linalg.norm(p[neighbors]-p[i],axis=1)))
        q[i]+=h*np.array([.005,-.003,.004])
        moved.append(i)
    if len(moved)!=2 or np.array_equal(p,q):
        raise AssertionError("nontrivial nonnested relocation required")
    analyze(q,t,r)
    outside=a.neighbors<0
    path=root/"target.npz"
    np.savez_compressed(path,format=np.array(1),points=q,cells=t,regions=r,
                        exterior_faces=a.faces[outside],exterior_tags=tags[outside])
    recipe=root/"target.json"
    bundle._write_json(recipe,{"version":1,"units":"m","geometry":{"type":"tet_mesh","path":path.name}})
    target=root/"target"
    bundle.build(recipe,target)
    return target,moved


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("executable","mpiexec","out"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    root=a.out.resolve();root.mkdir(parents=True)
    exe,mpi=a.executable.resolve(),a.mpiexec.resolve()
    recipe=root/"source.json"
    bundle._write_json(recipe,{"version":1,"units":"m","geometry":{
        "type":"tube","stations":[{"x":0,"radius":1,"thickness":.2},
        {"x":3,"radius":1,"thickness":.2}],"sectors":8,"radial_layers":2,
        "axial_size":1,"wall_layers":2}})
    source=root/"source";bundle.build(recipe,source)
    target,moved=relocate(source,root)
    opts={"scheme":"bdf2","rcr_count":0}
    cfg={"native":opts,"mode":"reference"}
    source_run=root/"source-run";source_run.mkdir()
    case,part=prep(exe,mpi,source_run,source,"bdf2",2)
    checkpoint,log=solve(exe,mpi,source_run,"partial",case,part,2,["-stop_after",3])
    check_steps(log,[1,2,3])
    _,fields,rec=read(source,part,checkpoint,opts)
    assert rec["checkpoint"]["step"]==3
    assert np.max(np.abs(fields["physical"][:,:3]))>0
    outputs={};reports={}
    for ranks in (1,2):
        folder=root/f"target-{ranks}";folder.mkdir()
        target_case,target_part=prep(exe,mpi,folder,target,"bdf2",ranks)
        archive=folder/"pipeline"
        pipeline=nr.export(source,target,part,checkpoint,target_part,archive,cfg)
        nr.verify(source,target,part,checkpoint,target_part,archive,cfg)
        final,log=solve(exe,mpi,folder,"continued",target_case,target_part,ranks,
                        ["-fsi_import_state",archive/"import"])
        assert "fsi_transfer_import accepted_step=3" in log
        check_steps(log,[4,5])
        _,outputs[ranks],observed=read(target,target_part,final,opts)
        assert observed["checkpoint"]["step"]==5
        reports[str(ranks)]={"clock":observed["checkpoint"],
                             "ghost_error":observed["max_ghost_absolute_error"],
                             "pipeline_import_manifest_sha256":pipeline["import_manifest_sha256"]}
    err=difference(outputs[1],outputs[2]);assert err<2e-8,err
    bundle._write_json(root/"summary.json",{"mode":"reference","scheme":"bdf2",
        "relocated_source_nodes":moved,"accepted_step_before":3,"accepted_step_after":5,
        "rank_results":reports,"rank_count_max_difference":err,
        "physical_continuation_verified":True,
        "scope":"real nonnested interior relocation, fixed material/exterior traces, no strict divergence claim"})


if __name__=="__main__":
    main()
