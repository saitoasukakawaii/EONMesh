"""Actual multi-process star execution; compare deterministic serial result."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmark_large_mesh import grid
from eonmesh.bundle import build,_hash,_write_json
from eonmesh.quality import analyze
from eonmesh.transform import transform,verify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mpiexec");p.add_argument("out",type=Path)
    a=p.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    xyz,t=grid(5);r=np.full(len(t),10)
    q=analyze(xyz,t,r)
    np.savez(root/"mesh.npz",format=np.array(1),points=xyz,cells=t,regions=r,
             exterior_faces=q.faces,exterior_tags=np.full(len(q.faces),3))
    _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":{"type":"tet_mesh","path":"mesh.npz"}})
    source=root/"source";build(root/"recipe.json",source)
    marks={"source_manifest_sha256":_hash(source/"manifest.json"),
           "marked_cell_ids":list(range(1,len(t)+1))}
    cfg={"parts":4,"workers":1,"max_edges":40}
    _write_json(root/"marks.json",marks);_write_json(root/"settings.json",cfg)
    serial=transform(source,root/"serial","refine",cfg,marks)
    assert serial["operations"]
    cmd=[a.mpiexec,"-n","2",sys.executable,"-m","eonmesh.mpi_refine",str(source),
         "--marking",str(root/"marks.json"),"--settings",str(root/"settings.json"),"-o",str(root/"parallel")]
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
    (root/"mpi.log").write_text(r.stdout+r.stderr)
    if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    observed=json.loads(r.stdout.strip().splitlines()[-1])
    assert observed["mpi_ranks"]==2 and min(observed["star_tasks_per_rank"])>0,observed
    other=verify(source,root/"parallel")
    assert serial["operations"]==other["operations"]
    with np.load(root/"serial"/"mesh.npz") as s,np.load(root/"parallel"/"mesh.npz") as q:
        for key in s.files:np.testing.assert_array_equal(s[key],q[key])
    observed["cross_partition_stars"]=sum(len(v["owner_partitions"])>1 for v in other["operations"])
    _write_json(root/"mpi-summary.json",observed)
    print("mpi_refine",json.dumps(observed),flush=True)


if __name__=="__main__":main()
