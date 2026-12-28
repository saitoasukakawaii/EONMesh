"""Synthetic transport fixture, separate from the real solver qualification."""
import tempfile
import hashlib
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import bundle, nonnested_restart as nr, packed_state
from eonmesh.partition import _load
from tests.test_fsi_kinematic_transfer import fixture, fields
from tests.test_multiport_transport import partition as synthetic_legacy_partition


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


def synthetic_packed_partition(path,data,ranks):
    """Build a transport-only packed fixture, not a native MPI solver partition.

    The source arrays are independently constructed by the synthetic legacy
    fixture. Auxiliary CSR fields are not a solver qualification.
    """
    import h5py
    synthetic_legacy_partition(path,data,ranks)
    rows=[]
    for rank in range(ranks):
        legacy=path/f"rank_{rank}.h5"
        with h5py.File(legacy,"r") as f:
            arrays={k:np.asarray(f[k][:],dtype=dtype) if k in f else np.empty(0,dtype=dtype)
                    for k,dtype in packed_state.TYPES.items()}
        arrays["cell_offsets"]=np.arange(0,len(arrays["cell_nodes"])+1,4,dtype=packed_state.I32)
        arrays["topological_dimension"]=np.array([3],dtype=packed_state.I32)
        arrays["fingerprint"]=np.array([765],dtype=packed_state.U64)
        rows.append(arrays);legacy.unlink()
    target=path/"partition.h5"
    with h5py.File(target,"x") as f:
        f["schema"]=np.array([1,ranks],dtype=packed_state.I64)
        group=f.create_group("data");offsets=f.create_group("offsets")
        for name in packed_state.TYPES:
            group[name]=np.concatenate([row[name] for row in rows])
            offsets[name]=np.array([0,*np.cumsum([len(row[name]) for row in rows])],
                                   dtype=packed_state.I64)
    digests=[]
    for row in rows:
        h=hashlib.sha256()
        for name,values in sorted(row.items()):
            if name=="fingerprint":continue
            h.update(name.encode()+bytes(1)+values.dtype.str.encode()+bytes(1))
            h.update(np.array([len(values)],dtype="<i8").tobytes())
            h.update(values.tobytes())
        digests.append(h.hexdigest())
    bundle._write_json(path/"packed.json",dict(schema="eonsim.native-packed-tet4-v1",
        format=1,parts=ranks,manifest_sha256=bundle._hash(path/"manifest.yaml"),
        partition_sha256=bundle._hash(target),rank_array_sha256=digests,fingerprint="765"))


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

    def test_strict_preflight_rejects_previous_history_atomically(self):
        import h5py
        from eonmesh.domains import split
        from eonmesh.divergence_projection import FixedTraceFluxError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=mesh(root,"source",False);target=mesh(root,"target",True)
            old,new=_load(source),_load(target)
            sp,tp,ck=root/"sp",root/"tp",root/"ck"
            partition(sp,old);partition(tp,new);synthetic_checkpoint(ck,old,"bdf2")
            cfg={"native":{"scheme":"bdf2"},"mode":"strict_current"}
            good=nr.preflight(source,sp,ck,cfg)
            self.assertTrue(good["fixed_trace_compatible"])
            self.assertFalse(good["physical_continuation_verified"])
            fluid,solid=split(*old[:5])
            with h5py.File(ck/"state_rank0.h5","r+") as h:
                values=h["previous_physical"][:].reshape(-1,10)
                # Preserve exact interface velocity equality while adding
                # a nonzero net flux at only the previous accepted level.
                x=old[0].copy()
                x[fluid.global_ids]+=values[fluid.global_ids,4:7]
                delta=.1*x
                values[fluid.global_ids,:3]+=delta[fluid.global_ids]
                values[solid.global_ids,7:10]+=delta[solid.global_ids]
                h["previous_physical"][:]=values.ravel()
            bad=nr.preflight(source,sp,ck,cfg)
            self.assertTrue(bad["levels"]["endpoint"]["fixed_trace_compatible"])
            self.assertFalse(bad["levels"]["previous"]["fixed_trace_compatible"])
            out=root/"rejected"
            with patch.object(nr.ref,"export",side_effect=AssertionError("no reference solve")):
                with self.assertRaises(FixedTraceFluxError) as cm:
                    nr.export(source,target,sp,ck,tp,out,cfg)
            self.assertEqual(cm.exception.level,"previous")
            self.assertEqual(cm.exception.report,bad["levels"]["previous"])
            self.assertFalse(out.exists())
            self.assertFalse(list(root.glob(".nonnested-restart-*")))

    def test_packed_target_replay_integrity_and_hash_bound(self):
        for ranks in (1,3):
            with self.subTest(ranks=ranks), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();source=mesh(root,"source",False);target=mesh(root,"target",True)
                old,new=_load(source),_load(target)
                sp,tp,ck=root/"sp",root/"tp",root/"ck"
                partition(sp,old);synthetic_packed_partition(tp,new,ranks)
                synthetic_checkpoint(ck,old,"backward_euler")
                cfg={"native":{"scheme":"backward_euler"}}
                dest=root/"result"
                saved=nr.export(source,target,sp,ck,tp,dest,cfg)
                original=bundle._hash
                with (patch.object(bundle,"_hash",wraps=original) as archive_hash,
                      patch.object(nr.bridge,"_hash",wraps=original) as bridge_hash,
                      patch.object(packed_state,"_hash",wraps=original) as packed_hash):
                    self.assertEqual(nr.verify(source,target,sp,ck,tp,dest,cfg),saved)
                count=sum(call.args[0]==tp/"partition.h5"
                          for mock in (archive_hash,bridge_hash,packed_hash)
                          for call in mock.call_args_list)
                self.assertEqual(count,3)
                # Tamper the producer receipt after _parts finishes, without
                # changing the HDF5 bytes or the archived rank receipts.
                reconstruct=nr.bridge._parts
                def change_after_read(mesh_path,partition_path,tolerance):
                    result=reconstruct(mesh_path,partition_path,tolerance)
                    if partition_path==tp:
                        with (tp/"packed.json").open("a") as f:f.write(" ")
                    return result
                with patch.object(nr.bridge,"_parts",side_effect=change_after_read):
                    with self.assertRaisesRegex(ValueError,"target native partition changed"):
                        nr.verify(source,target,sp,ck,tp,dest,cfg)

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
