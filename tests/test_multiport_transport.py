"""Synthetic two-port native-state transport; never solver evidence."""
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import bundle, tube
from eonmesh.config import load_json
from eonmesh.domains import label_faces
from eonmesh.native_state import read
from eonmesh.partition import _load
from eonmesh.quality import analyze
from eonmesh.restart_bridge import pack

PORTS=np.array([2.,.031,101.,.047])
HISTORY=np.array([.03,.025,.12,.045,.041,.19])
CFG={"scheme":"bdf2","rcr_count":2}


def mesh(root):
    p,t,r,boundary=tube.generate({"type":"tube","stations":[
        {"x":0,"radius":1,"thickness":.25},{"x":2,"radius":1,"thickness":.25}],
        "sectors":8,"radial_layers":2,"wall_layers":2,"axial_size":1},1.)
    boundary[next(face for face,tag in boundary.items() if tag==2)]=101
    a=analyze(p,t,r);tags=label_faces(a,boundary);outside=a.neighbors<0
    np.savez_compressed(root/"mesh.npz",format=np.array(1),points=p,cells=t,regions=r,
                        exterior_faces=a.faces[outside],exterior_tags=tags[outside])
    bundle._write_json(root/"recipe.json",{"version":1,"units":"m",
        "geometry":{"type":"tet_mesh","path":"mesh.npz"}})
    dest=root/"mesh";bundle.build(root/"recipe.json",dest)
    return dest


def partition(root,data,ranks):
    import h5py
    p,t,r,a,tags,_=data;n=len(p);m=len(t)
    root.mkdir()
    (root/"manifest.yaml").write_text(f"version: 1\nranks: {ranks}\nglobal_nodes: {n}\nglobal_cells: {m}\n")
    node_chunks=np.array_split(np.arange(n),ranks)
    cell_chunks=np.array_split(np.arange(m),ranks)
    owners=np.empty(n,dtype=np.int64)
    for rank,ids in enumerate(node_chunks):owners[ids]=rank
    meta=[];orders=[];begin=0
    for rank,(owned,cells) in enumerate(zip(node_chunks,cell_chunks)):
        order=np.r_[owned,np.flatnonzero(owners!=rank)]
        local=np.empty(n,dtype=np.int64);local[order]=np.arange(n)
        faces=np.flatnonzero((a.neighbors<0)&np.isin(a.owners,cells))
        row=np.array([2,rank,ranks,len(owned),begin,n,m],dtype=np.int64)
        arrays=dict(meta=row,node_ids=order+1,coordinates=p[order],
            algebra_ids=order,owners=owners[order],cell_ids=cells+1,
            cell_nodes=local[t[cells]],cell_tags=r[cells],face_ids=faces+1,
            face_nodes=local[a.faces[faces]],face_tags=tags[faces])
        with h5py.File(root/f"rank_{rank}.h5","x") as h:
            for k,v in arrays.items():h[k]=np.asarray(v).ravel()
        meta.append(row);orders.append(order);begin+=len(owned)
    return meta,orders


def checkpoint(root,meta,orders):
    import h5py
    root.mkdir()
    (root/"manifest").write_text(f"EONSim_checkpoint_v3 {len(meta)} 3 0.3 0.1\n")
    for rank,(row,order) in enumerate(zip(meta,orders)):
        n=len(order);physical=np.zeros((n,10));displacement=np.zeros((n,3))
        arrays=dict(metadata=np.array([3,*row[1:],42,3],dtype=np.uint64),
            clock=np.array([.3,.1]),reduced=np.zeros(1),physical=physical,
            solid_displacement=displacement,previous_physical=physical.copy(),
            previous_displacement=displacement.copy(),rigid=np.zeros(2),
            previous_rigid=np.zeros(2),time_metadata=np.array([.1]),
            transfer_physics_signature=np.array([123.,456.]),
            transfer_rcr_ports=PORTS,rcr_capacitor=HISTORY)
        with h5py.File(root/f"state_rank{rank}.h5","x") as h:
            for k,v in arrays.items():h[k]=np.asarray(v).ravel()


@unittest.skipUnless(find_spec("scipy") and find_spec("h5py"),"requires SciPy and HDF5")
class MultiportTransportTests(unittest.TestCase):
    def test_two_rank_source_and_one_rank_target(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=mesh(root);data=_load(source)
            old,new,ck=root/"old",root/"new",root/"checkpoint"
            meta,orders=partition(old,data,2);partition(new,data,1)
            checkpoint(ck,meta,orders)
            _,fields,audit=read(source,old,ck,CFG)
            np.testing.assert_array_equal(audit["global_state"]["transfer_rcr_ports"],PORTS)
            np.testing.assert_array_equal(audit["global_state"]["rcr_capacitor"],HISTORY)
            neutral=root/"neutral";neutral.mkdir()
            state=neutral/"reference-state.npz"
            np.savez_compressed(state,format=np.array(1),points=data[0],cells=data[1],
                                regions=data[2],**fields)
            receipt=dict(schema="eonmesh.neutral-fsi-state",native_restart_compatible=False,
                         target_manifest_sha256=bundle._hash(source/"manifest.json"),
                         state_sha256=bundle._hash(state),source=audit)
            bundle._write_json(neutral/"state.json",receipt)
            dest=root/"import";pack(source,neutral,new,dest)
            with h5py.File(dest/"transfer_rank0.h5","r") as h:
                np.testing.assert_array_equal(h["transfer_rcr_ports"][:],PORTS)
                np.testing.assert_array_equal(h["rcr_capacitor"][:],HISTORY)
            # A discrepancy below the generic state tolerance must still fail.
            with h5py.File(ck/"state_rank1.h5","r+") as h:h["rcr_capacitor"][3]+=1e-12
            with self.assertRaisesRegex(ValueError,"RCR global checkpoint history differs"):
                read(source,old,ck,CFG)
            with h5py.File(ck/"state_rank1.h5","r+") as h:h["rcr_capacitor"][:]=HISTORY
            # Both ranks agree on a valid-looking but nonexistent outlet.
            for rank in range(2):
                with h5py.File(ck/f"state_rank{rank}.h5","r+") as h:h["transfer_rcr_ports"][2]=102.
            with self.assertRaisesRegex(ValueError,"absent from physical outlets"):
                read(source,old,ck,CFG)
            # Independently test the target pack boundary gate.
            invalid=load_json(neutral/"state.json")
            invalid["source"]["global_state"]["transfer_rcr_ports"][2]=102.
            bundle._write_json(neutral/"state.json",invalid)
            with self.assertRaisesRegex(ValueError,"absent from physical outlets"):
                pack(source,neutral,new,root/"bad-import")
            self.assertFalse((root/"bad-import").exists())
