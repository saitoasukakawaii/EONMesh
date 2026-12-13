"""EONMesh collective rank-layout HDF5 format v1; not EONSim native HDF5."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import sys
import time
import numpy as np

from .bundle import _hash,_write_json
from .config import load_json
from .distributed import phase,reconstruct

GROUPS={"nodes":("node_ids","coordinates"),
        "cells":("cell_ids","cells","regions","anatomy","adjacency"),
        "ghosts":("ghost_ids","ghost_ranks"),
        "faces":("physical_faces",)}
COUNT={"nodes":"owned_nodes","cells":"owned_cells","ghosts":"ghost_cells","faces":"physical_faces"}


def _h5(comm):
    def check():
        import h5py
        if not h5py.get_config().mpi:
            raise ValueError("MPI-enabled h5py required; refusing serial HDF5 fallback")
        return h5py
    return phase(comm,check)


def _offsets(meta,group):
    return np.r_[0,np.cumsum([r[COUNT[group]] for r in meta["rank_counts"]],dtype=np.int64)]


def _io(h5,d,offset,arr,write):
    """Force collective I/O even for ranks with zero rows."""
    a=np.ascontiguousarray(arr)
    n=len(a)
    # A globally empty contiguous HDF5 dataset has no allocated address.
    # All participants consistently skip its transfer. Locally empty ranks
    # still participate in every globally nonempty collective operation.
    if d.shape[0]==0:
        if n!=0:raise ValueError("nonempty local rows for globally empty dataset")
        return a
    fs=d.id.get_space()
    ms=h5.h5s.create_simple((max(n,1),)+a.shape[1:])
    if n:
        fs.select_hyperslab((int(offset),)+(0,)*(a.ndim-1),a.shape)
        buffer=a
    else:
        fs.select_none();ms.select_none()
        buffer=np.empty((1,)+a.shape[1:],dtype=a.dtype)
    dxpl=h5.h5p.create(h5.h5p.DATASET_XFER)
    dxpl.set_dxpl_mpio(h5.h5fd.MPIO_COLLECTIVE)
    if write:d.id.write(ms,fs,buffer,dxpl=dxpl)
    else:d.id.read(ms,fs,buffer,dxpl=dxpl)
    return buffer[:n]


def _metadata_arrays(meta):
    return {group:_offsets(meta,group) for group in GROUPS}


def _file(comm,path,arrays,meta,write):
    h5=_h5(comm)
    with h5.File(path,"w" if write else "r",driver="mpio",comm=comm) as f:
        expected={"rank_offsets",*GROUPS.keys()}
        if write:
            f.attrs["schema"]="eonmesh.distributed-tet4"
            f.attrs["version"]=1
            f.attrs["parts"]=comm.size
            f.attrs["source_partition_sha256"]=meta["source_partition_sha256"]
            f.create_group("rank_offsets")
            for group in GROUPS:f.create_group(group)
        else:
            phase(comm,lambda:_assert(set(f.keys())==expected and
                f.attrs["schema"]=="eonmesh.distributed-tet4" and f.attrs["version"]==1 and
                f.attrs["parts"]==comm.size and f.attrs["source_partition_sha256"]==meta["source_partition_sha256"],
                "HDF5 schema or source mismatch"))
        for group,names in GROUPS.items():
            off=_offsets(meta,group)
            if write:
                ds=f["rank_offsets"].create_dataset(group,shape=off.shape,dtype=np.int64)
                # One collective transfer; rank zero owns tiny metadata, others select none.
                _io(h5,ds,0,off if comm.rank==0 else off[:0],True)
            else:
                ds=f["rank_offsets"][group]
                phase(comm,lambda:_assert(np.array_equal(ds[:],off),"HDF5 offsets differ"))
            start=int(off[comm.rank])
            for name in names:
                a=np.ascontiguousarray(arrays[name])
                shape=(int(off[-1]),)+a.shape[1:]
                if write:
                    d=f[group].create_dataset(name,shape=shape,dtype=a.dtype)
                    _io(h5,d,start,a,True)
                else:
                    d=f[group][name]
                    phase(comm,lambda:_assert(d.shape==shape and d.dtype==a.dtype,"HDF5 dataset shape/dtype differs"))
                    actual=_io(h5,d,start,np.empty_like(a),False)
                    phase(comm,lambda:_assert(np.array_equal(actual,a),f"HDF5 readback differs: {group}/{name}"))
        if not write:
            phase(comm,lambda:_assert(set(f["rank_offsets"].keys())==set(GROUPS)
                 and all(set(f[group].keys())==set(names) for group,names in GROUPS.items()),"unexpected dataset"))
        if write:f.flush()


def _assert(condition,message):
    if not condition:raise ValueError(message)


def export(comm,source,destination):
    from mpi4py import MPI
    source=Path(source).resolve();dest=Path(destination).absolute()
    _h5(comm)
    def prepare():
        if comm.rank==0:
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            if dest.resolve()==source or source in dest.resolve().parents or dest.resolve() in source.parents:
                raise ValueError("destination must be separate from source shards")
            dest.parent.mkdir(parents=True,exist_ok=True)
    phase(comm,prepare)
    start=time.perf_counter();arrays,meta=reconstruct(comm,source)
    topology=comm.allreduce(time.perf_counter()-start,op=MPI.MAX)
    temporary=TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-mpio-") if comm.rank==0 else None
    stage=Path(comm.bcast(temporary.name if comm.rank==0 else None,root=0))
    try:
        file=stage/"mesh.h5"
        start=time.perf_counter();_file(comm,file,arrays,meta,True)
        write=comm.allreduce(time.perf_counter()-start,op=MPI.MAX)
        start=time.perf_counter();_file(comm,file,arrays,meta,False)
        read=comm.allreduce(time.perf_counter()-start,op=MPI.MAX)
        def publish():
            if comm.rank==0:
                if _hash(source/"partition.json")!=meta["source_partition_sha256"]:
                    raise ValueError("source partition changed during export")
                report={**meta,"hdf5_sha256":_hash(file),"bytes":file.stat().st_size,
                        "topology_seconds":topology,"collective_write_seconds":write,
                        "collective_readback_seconds":read,
                        "schema":"eonmesh.distributed-tet4","driver":"mpio",
                        "scope":"distributed topology from existing RCB shards; not EONSim native format"}
                _write_json(stage/"distributed.json",report)
                if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
                stage.rename(dest)
                return report
        result=phase(comm,publish)
        return comm.bcast(result,root=0)
    finally:
        if temporary is not None:temporary.cleanup()


def verify(comm,source,destination):
    root=Path(destination)
    def receipt():
        if set(p.name for p in root.iterdir())!={"mesh.h5","distributed.json"}:
            raise ValueError("unexpected distributed artifact files")
        report=load_json(root/"distributed.json")
        if comm.rank==0 and (_hash(root/"mesh.h5")!=report["hdf5_sha256"] or
                              (root/"mesh.h5").stat().st_size!=report["bytes"]):
            raise ValueError("HDF5 checksum mismatch")
        return report
    report=phase(comm,receipt)
    arrays,meta=reconstruct(comm,source)
    phase(comm,lambda:_assert(all(report[k]==v for k,v in meta.items()) and
        report["driver"]=="mpio" and report["schema"]=="eonmesh.distributed-tet4","distributed receipt mismatch"))
    _file(comm,root/"mesh.h5",arrays,meta,False)
    return report


def main(argv=None):
    from mpi4py import MPI
    comm=MPI.COMM_WORLD
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["export","check"])
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args(argv)
    try:
        report=(export if a.action=="export" else verify)(comm,a.source,a.destination)
        if comm.rank==0:print(json.dumps(report,allow_nan=False),flush=True)
        return 0
    except Exception as exc:
        print(f"rank {comm.rank}: {exc}",file=sys.stderr,flush=True)
        # An unexpected native collective failure must not leave other ranks
        # blocked. No output is published before independent readback.
        comm.Abort(1)
        return 1


if __name__=="__main__":raise SystemExit(main())
