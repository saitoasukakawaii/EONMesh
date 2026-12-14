"""Integrity and full-file read-count contract for a packed audit snapshot."""
import hashlib
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import packed_state as ps
from eonmesh.bundle import _hash, _write_json


def fixture(root,ranks=3):
    import h5py
    manifest=root/"manifest.yaml"
    manifest.write_text("test fixture\n")
    rows=[]
    for rank in range(ranks):
        arrays={k:np.arange(rank+1,dtype=dtype) for k,dtype in ps.TYPES.items()}
        arrays["topological_dimension"]=np.array([3],dtype=ps.I32)
        arrays["fingerprint"]=np.array([987],dtype=ps.U64)
        rows.append(arrays)
    path=root/"partition.h5"
    with h5py.File(path,"w") as f:
        f["schema"]=np.array([1,ranks],dtype=ps.I64)
        data=f.create_group("data");offsets=f.create_group("offsets")
        for k in ps.TYPES:
            data[k]=np.concatenate([row[k] for row in rows])
            offsets[k]=np.array([0,*np.cumsum([len(row[k]) for row in rows])],dtype=ps.I64)
    digests=[]
    for row in rows:
        h=hashlib.sha256()
        for k in sorted(row):
            if k=="fingerprint":continue
            v=row[k]
            h.update(k.encode()+b"\0"+v.dtype.str.encode()+b"\0")
            h.update(np.array([len(v)],dtype="<i8").tobytes())
            h.update(v.tobytes())
        digests.append(h.hexdigest())
    _write_json(root/"packed.json",dict(schema="eonsim.native-packed-tet4-v1",format=1,
        parts=ranks,manifest_sha256=_hash(manifest),partition_sha256=_hash(path),
        rank_array_sha256=digests,fingerprint="987"))
    return rows


@unittest.skipUnless(find_spec("h5py"),"requires HDF5")
class PackedAuditTests(unittest.TestCase):
    def test_rank_independent_full_file_digest(self):
        for ranks in (1,3,8):
            with self.subTest(ranks=ranks), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);rows=fixture(root,ranks)
                with patch.object(ps,"_hash",wraps=_hash) as hashes:
                    audit=ps.PackedAudit(root,ranks)
                    for rank in range(ranks):
                        actual=audit.read(rank)
                        self.assertEqual(set(actual),set(rows[rank]))
                        for k in actual:np.testing.assert_array_equal(actual[k],rows[rank][k])
                    audit.verify()
                count=sum(call.args[0]==root/"partition.h5" for call in hashes.call_args_list)
                self.assertEqual(count,2)
                for k,v in ps.rank_arrays(root,0,ranks).items():
                    np.testing.assert_array_equal(v,rows[0][k])

    def test_rank_and_final_tamper_rejected(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            audit=ps.PackedAudit(root,3)
            audit.read(0)
            with h5py.File(root/"partition.h5","r+") as f:
                f["data"]["coordinates"][1]=99.
            with self.assertRaisesRegex(ValueError,"rank array digest differs"):
                audit.read(1)
            with self.assertRaisesRegex(ValueError,"changed during audit"):
                audit.verify()

    def test_receipt_manifest_and_ambiguous_layout_rejected(self):
        for name in ("packed.json","manifest.yaml","rank_0.h5"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);fixture(root)
                audit=ps.PackedAudit(root,3)
                with (root/name).open("a") as f:f.write(" ")
                with self.assertRaisesRegex(ValueError,"changed during audit|ambiguous"):
                    audit.verify()
