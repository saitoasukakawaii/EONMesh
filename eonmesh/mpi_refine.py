"""MPI-coordinated evaluation of independent refinement stars.

Rank zero owns source connectivity, selects a globally consistent set of
edge stars, distributes compact local geometry tasks, then performs the
ordinary independently verified publication. Workers never mutate shared
mesh files. This is a transitional MPI algorithm, not a fully distributed
memory mesh data structure.
"""
import argparse
import json
import sys
from pathlib import Path

from .config import load_json
from .refine import evaluate_star
from .transform import transform


def _local(chunk):
    result=[]
    for index,task in chunk:
        try:
            result.append((index,evaluate_star(task),None))
        except Exception as exc:
            result.append((index,None,str(exc)))
    return result


def main(argv=None):
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise RuntimeError("mpi_refine requires mpi4py and a compatible MPI runtime") from exc
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--marking",type=Path,required=True)
    parser.add_argument("--settings",type=Path)
    parser.add_argument("-o","--out",type=Path,required=True)
    args=parser.parse_args(argv)
    comm=MPI.COMM_WORLD;rank=comm.rank;size=comm.size
    if rank!=0:
        while comm.bcast(None,root=0)!="stop":
            local=comm.scatter(None,root=0)
            comm.gather(_local(local),root=0)
        return 0
    counts=[0]*size

    def distribute(tasks):
        chunks=[[] for _ in range(size)]
        for i,task in enumerate(tasks):chunks[i%size].append((i,task))
        for i,c in enumerate(chunks):counts[i]+=len(c)
        comm.bcast("evaluate",root=0)
        local=comm.scatter(chunks,root=0)
        result=comm.gather(_local(local),root=0)
        flat=sorted((item for group in result for item in group),key=lambda x:x[0])
        if len(flat)!=len(tasks) or [x[0] for x in flat]!=list(range(len(tasks))):
            raise RuntimeError("incomplete MPI star evaluation")
        errors=[x[2] for x in flat if x[2] is not None]
        if errors:raise RuntimeError("MPI star evaluation failed: "+errors[0])
        return [x[1] for x in flat]

    try:
        cfg=load_json(args.settings) if args.settings else {}
        receipt=transform(args.source,args.out,"refine",cfg,load_json(args.marking),
                          evaluator=distribute)
        print(json.dumps({"mpi_ranks":size,"star_tasks_per_rank":counts,
                          "operations":len(receipt["operations"]),
                          "output_tetrahedra":receipt["output_tetrahedra"]},allow_nan=False))
        return 0
    except (OSError,ValueError,RuntimeError,KeyError,OverflowError) as exc:
        print("eonmesh mpi-refine: "+str(exc),file=sys.stderr)
        return 1
    finally:
        comm.bcast("stop",root=0)


if __name__=="__main__":raise SystemExit(main())
