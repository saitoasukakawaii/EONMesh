"""Real Gmsh reference ordering and pinned native optimizer integration."""
import os
import tempfile
import unittest
from pathlib import Path

from eonmesh.curved import _key, _model, _snapshot, optimize, tensor_order

try:
    import gmsh
except (ImportError,OSError):
    gmsh=None


class CurvedPureTests(unittest.TestCase):
    def test_orientation_invariant_face_key(self):
        self.assertEqual(_key((11,23,37,49),(1,2),3),
                         _key((23,37,49,11),(2,2),3))
        self.assertEqual(_key((11,23,37,49),(0,0),2),
                         (0,0,(11,0,0,0,0,0,0,0),(1,0,0,0,0,0,0,0)))


@unittest.skipUnless(gmsh is not None,"requires Gmsh runtime")
class GmshCurvedTests(unittest.TestCase):
    def fixture(self,path,p,version,segments=1):
        gmsh.initialize(readConfigFiles=False,interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal",0)
            gmsh.model.add("cube")
            tag=gmsh.model.occ.addBox(0,0,0,1,1,1)
            gmsh.model.occ.synchronize()
            for _,edge in gmsh.model.getEntities(1):
                gmsh.model.mesh.setTransfiniteCurve(edge,segments+1)
            for _,face in gmsh.model.getEntities(2):
                gmsh.model.mesh.setTransfiniteSurface(face)
                gmsh.model.mesh.setRecombine(2,face)
                gmsh.model.addPhysicalGroup(2,[face],face)
            gmsh.model.mesh.setTransfiniteVolume(tag)
            gmsh.model.addPhysicalGroup(3,[tag],100)
            gmsh.model.setPhysicalName(3,100,"fluid")
            gmsh.model.mesh.generate(3)
            gmsh.option.setNumber("Mesh.SecondOrderIncomplete",0)
            gmsh.model.mesh.setOrder(p)
            nodes,_,_=gmsh.model.mesh.getNodes(3,tag,includeBoundary=False)
            self.assertGreater(len(nodes),0)
            node=int(nodes[0])
            coord,param,_,_=gmsh.model.mesh.getNode(node)
            coord[0]+=.025
            coord[1]-=.015
            gmsh.model.mesh.setNode(node,coord,param)
            gmsh.option.setNumber("Mesh.MshFileVersion",version)
            gmsh.option.setNumber("Mesh.SaveAll",0)
            gmsh.write(str(path))
        finally:
            gmsh.finalize()

    def test_reference_order(self):
        gmsh.initialize(readConfigFiles=False,interruptible=False)
        try:
            for p in (2,3):
                for dim,kind in ((2,10 if p==2 else 36),(3,12 if p==2 else 92)):
                    self.assertEqual(len(set(tensor_order(gmsh.model.mesh,kind,p,dim))),(p+1)**dim)
        finally:
            gmsh.finalize()

    @unittest.skipUnless(os.environ.get("EONSIM_MESHOPT_HEX"),"requires actual EONHEX optimizer")
    def test_real_gmsh_curved_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for p,version in ((2,2.2),(3,4.1)):
                src=root/f"cube{p}.msh"
                self.fixture(src,p,version)
                with _model(src) as g:
                    before,groups,records=_snapshot(g)
                out=root/f"out{p}"
                report=optimize(src,out,degree=p,matrix_free=p==3)
                self.assertLess(report["energy_after"],report["energy_before"])
                self.assertGreater(report["after"]["certified_minimum"],0)
                with _model(out/"optimized.msh") as g:
                    after,new_groups,new_records=_snapshot(g)
                self.assertEqual(groups,new_groups)
                self.assertEqual(records,new_records)
                fixed={i for d,_,_,_,nodes in records.values() if d==2 for i in nodes}
                self.assertTrue(all(max(abs(a-b) for a,b in zip(before[i],after[i]))<1e-14 for i in fixed))
                self.assertTrue(any(before[i]!=after[i] for i in before.keys()-fixed))
                self.assertTrue((out/"geometry.eonhex").is_file())


    @unittest.skipUnless(os.environ.get("EONSIM_MESHOPT_HEX") and os.environ.get("EONSIM_MPIEXEC"),
                         "requires actual distributed EONHEX optimizer")
    def test_distributed_gmsh_curved_roundtrip(self):
        import numpy as np
        from eonmesh.bundle import _hash

        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for p in (2,3):
                src=root/f"strip{p}.msh"
                self.fixture(src,p,4.1,segments=2)
                source_hash=_hash(src)
                with _model(src) as g:
                    before,groups,records=_snapshot(g)
                results=[]
                for ranks in (1,2):
                    out=root/f"optimized-{p}-{ranks}"
                    report=optimize(src,out,degree=p,matrix_free=p==3,ranks=ranks)
                    self.assertEqual(report["ranks"],ranks)
                    self.assertEqual(report["cells"],8)
                    self.assertEqual(report["source_sha256"],source_hash)
                    self.assertEqual(report["input_eonhex_sha256"],_hash(out/"input.eonhex"))
                    self.assertEqual(report["output_eonhex_sha256"],_hash(out/"geometry.eonhex"))
                    with _model(out/"optimized.msh") as g:
                        after,new_groups,new_records=_snapshot(g)
                    self.assertEqual(groups,new_groups)
                    self.assertEqual(records,new_records)
                    fixed={i for d,_,_,_,nodes in records.values() if d==2 for i in nodes}
                    for i in fixed:
                        np.testing.assert_allclose(after[i],before[i],rtol=0,atol=1e-14)
                    self.assertTrue(any(np.max(np.abs(np.array(before[i])-after[i]))>1e-8
                                        for i in before.keys()-fixed))
                    self.assertGreater(report["after"]["certified_minimum"],0)
                    self.assertLess(report["energy_after"],report["energy_before"])
                    results.append((after,report))
                for i in before:
                    np.testing.assert_allclose(results[0][0][i],results[1][0][i],rtol=0,atol=2e-7)
                self.assertAlmostEqual(results[0][1]["energy_after"],results[1][1]["energy_after"],places=9)
                self.assertEqual(_hash(src),source_hash)
                rejected=root/f"too-many-{p}"
                with self.assertRaisesRegex(ValueError,"rank count exceeds"):
                    optimize(src,rejected,degree=p,ranks=9)
                self.assertFalse(rejected.exists())
