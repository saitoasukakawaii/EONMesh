"""Measure real independent rank-file output/readback on a generated cube.

Linux serial global layout, separate rank VTU files; no MPI-IO claim.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import meshio
from concurrent.futures import ThreadPoolExecutor

from benchmark_large_mesh import grid
from eonmesh.quality import analyze
from eonmesh.partition import _layout,_rank,_same_mesh
from eonmesh.bundle import _hash,_read,_write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("--grid",type=int,default=56)
    p.add_argument("--parts",type=int,default=8);p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    points,cells=grid(a.grid);regions=np.full(len(cells),10,dtype=np.int32)
    q=analyze(points,cells,regions)
    tags=np.full(len(q.faces),3,dtype=np.int32)
    data=(points,cells,regions,q,tags,None)
    layout=_layout(data,a.parts)
    result=[]
    for nworkers in (1,a.workers):
        directory=root/f"workers-{nworkers}";directory.mkdir()
        def write_rank(rank):
            volume,boundary,info=_rank(data,layout,rank)
            for name,m in (("volume",volume),("boundary",boundary)):
                if m is not None:meshio.write(directory/f"rank-{rank:04d}-{name}.vtu",m)
            return info
        start=time.perf_counter()
        with ThreadPoolExecutor(max_workers=nworkers) as pool:
            stats=list(pool.map(write_rank,range(a.parts)))
        write_seconds=time.perf_counter()-start
        assert sum(x["owned_cells"] for x in stats)==len(cells)
        hashes={};start=time.perf_counter()
        for rank in range(a.parts):
            volume,boundary,info=_rank(data,layout,rank)
            for name,m in (("volume",volume),("boundary",boundary)):
                if m is None:continue
                file=directory/f"rank-{rank:04d}-{name}.vtu"
                assert _same_mesh(_read(file),m)
                hashes[file.name]=_hash(file)
        read_seconds=time.perf_counter()-start
        size=sum(x.stat().st_size for x in directory.iterdir())
        result.append({"workers":nworkers,"write_seconds":write_seconds,"readback_seconds":read_seconds,
                       "bytes":size,"write_mib_per_second":size/2**20/write_seconds,
                       "sha256":hashes,"ranks":stats})
    assert result[0]["ranks"]==result[1]["ranks"]
    summary={"cells":len(cells),"points":len(points),"parts":a.parts,
             "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"runs":result}
    _write_json(root/"io.json",summary)
    print("partition_io",json.dumps({**summary,"runs":[{k:v for k,v in row.items() if k not in ("sha256","ranks")}
                                                       for row in result]},allow_nan=False),flush=True)


if __name__=="__main__":main()
