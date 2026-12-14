"""Read exact native rank hyperslabs without unpacking a packed partition."""
from pathlib import Path
import hashlib
import numpy as np
from .bundle import _hash
from .config import load_json

I64=np.dtype("<i8")
I32=np.dtype("<i4")
F64=np.dtype("<f8")
U64=np.dtype("<u8")
TYPES={
    "meta":I64,"topological_dimension":I32,"node_ids":I64,"coordinates":F64,
    "algebra_ids":I64,"owners":I32,"cell_ids":I64,"cell_nodes":I32,
    "cell_offsets":I32,"cell_tags":I32,"face_ids":I64,"face_nodes":I32,
    "face_tags":I32,"boundary_offsets":I64,"boundary_tags":I32,
    "region_offsets":I64,"region_tags":I32,"row_offsets":I64,"row_columns":I64,
    "fingerprint":U64}


def _paths(root):
    root=Path(root);path=root/"partition.h5"
    if not path.is_file() or path.is_symlink():
        raise ValueError("invalid packed native partition path/rank")
    if any(root.glob("rank_*.h5")):raise ValueError("ambiguous packed/legacy native partition")
    receipt_path=root/"packed.json";manifest=root/"manifest.yaml"
    if any(not p.is_file() or p.is_symlink() for p in (receipt_path,manifest)):
        raise ValueError("missing packed producer receipt or manifest")
    return path,receipt_path,manifest


def _receipt(receipt_path,ranks,manifest_sha,file_sha):
    receipt=load_json(receipt_path)
    if (receipt.get("schema")!="eonsim.native-packed-tet4-v1" or receipt.get("format")!=1
            or receipt.get("parts")!=ranks or len(receipt.get("rank_array_sha256",[]))!=ranks
            or manifest_sha!=receipt["manifest_sha256"]
            or (file_sha is not None and file_sha!=receipt["partition_sha256"])):
        raise ValueError("packed native partition identity differs")
    return receipt


def _read_rank(path,rank,ranks,receipt):
    import h5py
    if not 0<=rank<ranks:
        raise ValueError("invalid packed native partition path/rank")
    with h5py.File(path,"r") as f:
        if (set(f)!= {"schema","data","offsets"} or f["schema"].dtype!=I64
            or not np.array_equal(f["schema"][:],[1,ranks])
            or set(f["data"])!=set(TYPES) or set(f["offsets"])!=set(TYPES)):
            raise ValueError("packed native partition schema differs")
        arrays={}
        for name,dtype in TYPES.items():
            d=f["data"][name];p=f["offsets"][name]
            if p.dtype!=I64 or p.shape!=(ranks+1,) or d.dtype!=dtype or d.ndim!=1:
                raise ValueError("invalid packed dataset extent or dtype: "+name)
            off=p[:]
            if off[0]!=0 or off[-1]!=len(d) or np.any(off[1:]<off[:-1]):
                raise ValueError("invalid packed native offsets: "+name)
            lo,hi=map(int,off[rank:rank+2])
            if hi-lo>np.iinfo(np.int32).max:raise ValueError("packed local array exceeds native index range")
            arrays[name]=d[lo:hi]
    digest=hashlib.sha256()
    for name,v in sorted(arrays.items()):
        if name=="fingerprint":continue
        digest.update(name.encode()+b"\0"+v.dtype.str.encode()+b"\0")
        digest.update(np.array([len(v)],dtype=I64).tobytes());digest.update(v.tobytes())
    if digest.hexdigest()!=receipt["rank_array_sha256"][rank]:
        raise ValueError("packed rank array digest differs")
    if arrays["fingerprint"].shape!=(1,) or str(int(arrays["fingerprint"][0]))!=receipt["fingerprint"]:
        raise ValueError("packed fingerprint differs")
    if not np.array_equal(arrays["topological_dimension"],[3]):
        raise ValueError("packed partition requires Tet4")
    return arrays


def rank_arrays(root,rank,ranks,*,verify_file=True):
    """Standalone rank audit; retain the established per-call contract."""
    path,receipt_path,manifest=_paths(root)
    receipt=_receipt(receipt_path,ranks,_hash(manifest),_hash(path) if verify_file else None)
    return _read_rank(path,rank,ranks,receipt)


class PackedAudit:
    """One producer snapshot for a multi-rank audit.

    The complete packed HDF5 digest is checked at construction and verify().
    Every read independently checks its rank digest, exact layout and
    fingerprint against the initial receipt. The caller must verify before
    returning or publishing a successful audit. This is not a global cache.
    """

    def __init__(self,root,ranks):
        self.root=Path(root);self.ranks=ranks
        self.path,self.receipt_path,self.manifest=_paths(self.root)
        self.sha256=_hash(self.path)
        self.receipt_sha256=_hash(self.receipt_path)
        self.manifest_sha256=_hash(self.manifest)
        self._receipt=_receipt(self.receipt_path,ranks,self.manifest_sha256,self.sha256)

    def read(self,rank):
        _paths(self.root)
        return _read_rank(self.path,rank,self.ranks,self._receipt)

    def verify(self):
        _paths(self.root)
        if (_hash(self.path)!=self.sha256 or _hash(self.receipt_path)!=self.receipt_sha256
                or _hash(self.manifest)!=self.manifest_sha256):
            raise ValueError("packed native partition changed during audit")
