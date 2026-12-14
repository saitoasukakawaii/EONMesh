"""Synthetic transport fixture, separate from the real solver qualification."""
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import bundle, nonnested_restart as nr
from eonmesh.partition import _load
from tests.test_fsi_kinematic_transfer import fixture, fields


def mesh(root, name, moved):
    p,t,r,a,tags,_ = fixture(moved)
    outside = a.neighbors < 0
    inp = root / (name + ".npz")
    np.savez_compressed(inp, format=np.array(1), points=p, cells=t, regions=r,
                        exterior_faces=a.faces[outside], exterior_tags=tags[outside])
    recipe = root / (name + ".json")
    bundle._write_json(recipe, {"version":1,"units":"m","geometry":{"type":"tet_mesh","path":inp.name}})
    out = root / name
    bundle.build(recipe,out)
    return out


def partition(path, data):
    import h5py
    p,t,r,a,tags,_ = data
    n = len(p)
    path.mkdir()
    (path/"manifest.yaml").write_text(f"version: 1\nranks: 1\nglobal_nodes: {n}\nglobal_cells: {len(t)}\n")
    outside = a.neighbors < 0
    items = dict(meta=np.array([2,0,1,n,0,n,len(t)],dtype=np.int64),
                 node_ids=np.arange(1,n+1,dtype=np.int64),
                 coordinates=p,algebra_ids=np.arange(n,dtype=np.int64),
                 owners=np.zeros(n,dtype=np.int64),cell_ids=np.arange(1,len(t)+1,dtype=np.int64),
                 cell_nodes=t,cell_tags=r,face_ids=np.arange(1,int(outside.sum())+1,dtype=np.int64),
                 face_nodes=a.faces[outside],face_tags=tags[outside])
    with h5py.File(path/"rank_0.h5","w") as f:
        for k,v in items.items():
            f[k]=np.asarray(v).ravel()


def synthetic_checkpoint(path,data,scheme):
    import h5py
    n=len(data[0]);m=len(data[1]);path.mkdir()
    (path/"manifest").write_text("EONSim_checkpoint_v3 1 3 0.3 0.1\n")
    arrays=fields(data,scheme)
    arrays.update(metadata=np.array([3,0,1,n,0,n,m,42,3],dtype=np.uint64),
                  clock=np.array([.3,.1]),reduced=np.zeros(3),rigid=np.zeros(2),
                  transfer_physics_signature=np.array([123.,456.]))
    if scheme=="bdf2":
        arrays.update(previous_rigid=np.zeros(2),time_metadata=np.array([.1]))
    with h5py.File(path/"state_rank0.h5","w") as f:
        for k,v in arrays.items():
            f[k]=np.asarray(v).ravel()


@unittest.skipUnless(find_spec("scipy") and find_spec("h5py"),"requires SciPy and HDF5")
class NonnestedRestartTests(unittest.TestCase):
    def test_reference_and_strict_archive_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=mesh(root,"source",False);target=mesh(root,"target",True)
            old,new=_load(source),_load(target)
            sp,tp,ck=root/"sp",root/"tp",root/"ck"
            partition(sp,old);partition(tp,new);synthetic_checkpoint(ck,old,"bdf2")
            for mode in ("reference","strict_current"):
                cfg={"native":{"scheme":"bdf2"},"mode":mode}
                dest=root/mode
                rec=nr.export(source,target,sp,ck,tp,dest,cfg)
                self.assertFalse(rec["physical_continuation_verified"])
                self.assertEqual(rec["source_checkpoint"]["step"],3)
                with patch.object(nr.ref.p1_projection,"project",side_effect=AssertionError("no solve")):
                    with patch.object(nr.kin.dp,"project",side_effect=AssertionError("no solve")):
                        self.assertEqual(nr.verify(source,target,sp,ck,tp,dest,cfg),rec)
                self.assertEqual((dest/"corrected").exists(),mode=="strict_current")

    def test_rehashed_rank_field_tamper(self):
        import h5py
        from eonmesh.config import load_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=mesh(root,"source",False);target=mesh(root,"target",True)
            old,new=_load(source),_load(target)
            sp,tp,ck=root/"sp",root/"tp",root/"ck"
            partition(sp,old);partition(tp,new);synthetic_checkpoint(ck,old,"backward_euler")
            cfg={"native":{"scheme":"backward_euler"}}
            dest=root/"result"
            nr.export(source,target,sp,ck,tp,dest,cfg)
            rank=dest/"import"/"transfer_rank0.h5"
            with h5py.File(rank,"r+") as f:
                f["physical"][0]+=.1
            path=dest/"import"/"transfer.json"
            packed=load_json(path);packed["ranks"][0]["sha256"]=bundle._hash(rank)
            bundle._write_json(path,packed)
            path=dest/"pipeline.json"
            report=load_json(path);report["files_sha256"]=nr._hash_archive(dest)
            bundle._write_json(path,report)
            with self.assertRaisesRegex(ValueError,"HDF5 dataset differs"):
                nr.verify(source,target,sp,ck,tp,dest,cfg)

    def test_source_native_boundary_tags_are_audited(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=mesh(root,"source",False);target=mesh(root,"target",True)
            old,new=_load(source),_load(target)
            sp,tp,ck=root/"sp",root/"tp",root/"ck"
            partition(sp,old);partition(tp,new);synthetic_checkpoint(ck,old,"backward_euler")
            with h5py.File(sp/"rank_0.h5","r+") as f:
                f["face_tags"][0]=101
            cfg={"native":{"scheme":"backward_euler"}}
            out=root/"result"
            with self.assertRaisesRegex(ValueError,"exterior faces/tags"):
                nr.export(source,target,sp,ck,tp,out,cfg)
            self.assertFalse(out.exists())

    def test_settings_reject_implicit_mode_and_rcr(self):
        for cfg in ({"native":{"scheme":"bdf2"},"current":{}},
                    {"native":{"scheme":"generalized_alpha"},"mode":"strict_current"},
                    {"native":{"scheme":"bdf2","rcr_count":1}},
                    {"native":{"scheme":"bdf2"},"mode":"fallback"}):
            with self.assertRaises(ValueError):
                nr.settings(cfg)
