"""MOPT-27: geometric invariants and actual OCC surface constraint contracts."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh import cad, cad_slip
from eonmesh.quality import analyze

try:
    import gmsh
except (ImportError, OSError):
    gmsh = None


def fixture():
    points = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],
                       [.16,.45,0.],[.5,.5,1.]])
    cells = np.array([[4,0,1,5],[4,1,2,5],[4,2,3,5],[4,3,0,5]])
    return points, cells, np.full(4, 10, dtype=np.int64)


def plane(face, point):
    if face != 5:
        raise ValueError("unknown patch")
    q = np.asarray(point).copy()
    q[2] = 0.
    if not (0 < q[0] < 1 and 0 < q[1] < 1):
        raise ValueError("outside trimmed plane")
    return q, np.array([0.,0.,1.])


class SlipKernel(unittest.TestCase):
    def test_planar_tangential_move_and_independent_acceptance(self):
        x, cells, regions = fixture()
        source = x.copy()
        cfg = {"surfaces":[5]}
        before = analyze(x,cells,regions)
        y, after, receipt = cad_slip.relocate(
            x,cells,regions,{4:5},plane,cfg,scale=1.)
        self.assertTrue(np.array_equal(x,source))
        np.testing.assert_array_equal(y[[0,1,2,3,5]], source[[0,1,2,3,5]])
        self.assertEqual(y[4,2],0.)
        self.assertGreater(y[4,0],source[4,0])
        self.assertGreater(after.mean_ratio.min(),before.mean_ratio.min())
        self.assertAlmostEqual(after.volumes.sum(),before.volumes.sum(),places=14)
        self.assertEqual(receipt["moved_nodes"],1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cad_slip.write(folder, {"before":source,
                                    "classification":np.array([0,0,0,0,5,0]),
                                    "receipt":receipt}, cells, regions)
            cad_slip.verify(folder,y,cells,regions,cfg)
            tampered = y.copy()
            tampered[0,0] += .01
            with self.assertRaisesRegex(ValueError,"fixed node"):
                cad_slip.verify(folder,tampered,cells,regions,cfg)

    def test_material_junction_is_fixed(self):
        x,cells,regions = fixture()
        regions[2:] = 20
        y,_,r = cad_slip.relocate(x,cells,regions,{4:5},plane,{"surfaces":[5]},scale=1.)
        np.testing.assert_array_equal(y,x)
        self.assertEqual(r["eligible_nodes"],0)
        self.assertEqual(r["accepted_moves"],0)

    def test_projection_rejection_preserves_source(self):
        x,cells,regions = fixture()
        def rejected(face, point):
            if np.array_equal(point,x[4]):
                return plane(face,point)
            raise ValueError("trimmed hole")
        y,_,r = cad_slip.relocate(
            x,cells,regions,{4:5},rejected,{"surfaces":[5]},scale=1.)
        np.testing.assert_array_equal(y,x)
        self.assertEqual(r["accepted_moves"],0)
        self.assertGreater(r["projection_rejections"],0)

    def test_invalid_source_and_configuration(self):
        x,cells,regions = fixture()
        with self.assertRaisesRegex(ValueError,"classification"):
            cad_slip.relocate(x,cells,regions,{4:8},plane,{"surfaces":[5]},scale=1.)
        x[4,2] = .01
        with self.assertRaisesRegex(ValueError,"source CAD node"):
            cad_slip.relocate(x,cells,regions,{4:5},plane,{"surfaces":[5]},scale=1.)
        for bad in ({"surfaces":[True]}, {"surfaces":[1,1]}, {"surfaces":[1],"passes":0},
                    {"surfaces":[1],"step_fraction":.9}, {"surfaces":[1],"cad_tolerance":0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cad_slip.settings(bad)


@unittest.skipIf(gmsh is None,"install eonmesh[cad]")
class RealOCCSlip(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root/"box.brep"
        gmsh.initialize(readConfigFiles=False,interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal",0)
            gmsh.model.add("fixture")
            gmsh.model.occ.addBox(0,0,0,1,1,1)
            gmsh.model.occ.synchronize()
            gmsh.write(str(self.path))
        finally:
            gmsh.finalize()
        info = cad.inspect(self.path,"m")
        self.face = min(info["surfaces"],key=lambda s:s["center_of_mass"][2])["id"]
        self.volume = info["volumes"][0]["id"]

    def test_real_trimmed_projection_and_nonzero_move(self):
        with cad._model(self.path,1.,{}) as model:
            project = cad_slip.cad_projection(model,[self.face],1.,1e-6)
            q,n = project(self.face,np.array([.2,.3,.08]))
            np.testing.assert_allclose(q,[.2,.3,0.],atol=1e-10)
            self.assertAlmostEqual(abs(n[2]),1.)
            with self.assertRaises(ValueError):
                project(self.face,np.array([1.2,.5,.1]))
            with self.assertRaises(ValueError):
                project(self.face,np.array([0.,.5,.1]))
            x,cells,regions = fixture()
            y,a,r = cad_slip.relocate(
                x,cells,regions,{4:self.face},project,{"surfaces":[self.face]},scale=1.)
            self.assertEqual(r["moved_nodes"],1)
            self.assertGreater(y[4,0],x[4,0])
            self.assertAlmostEqual(y[4,2],0.,places=12)
            self.assertGreater(a.mean_ratio.min(),analyze(x,cells,regions).mean_ratio.min())

    def test_feature_guard_real_occ_bundle(self):
        from eonmesh.bundle import build, check

        cfg = {"version": 1, "units": "m", "geometry": {
            "type": "cad", "path": self.path.name, "size": .28,
            "volumes": {"10": [self.volume]}, "surfaces": {},
            "surface_slip": {"surfaces": [self.face], "max_moves": 100,
                             "feature_guard": {"sharp_angle_deg": 30., "corner_angle_deg": 30.}}}}
        recipe = self.root/"feature-recipe.json"
        recipe.write_text(json.dumps(cfg))
        out = self.root/"feature-bundle"
        self.assertEqual(build(recipe, out), check(out))
        receipt = json.loads((out/cad_slip.REPORT).read_text())
        self.assertGreater(receipt["eligible_nodes"], 0)
        guard = receipt["feature_guard"]
        self.assertGreater(guard["source_sharp_edges"], 0)
        self.assertGreater(guard["protected_nodes"], 0)
        self.assertEqual(guard["new_sharp_edges"], 0)
        self.assertTrue(guard["protected_coordinates_unchanged"])

    def test_recipe_bundle_and_offline_reconstruction(self):
        from eonmesh.bundle import build, check
        cfg = {"version":1,"units":"m","geometry":{
            "type":"cad","path":self.path.name,"size":.28,
            "volumes":{"10":[self.volume]},"surfaces":{},
            "surface_slip":{"surfaces":[self.face],"max_moves":100}}}
        recipe = self.root/"recipe.json"
        recipe.write_text(json.dumps(cfg))
        out = self.root/"bundle"
        build(recipe,out)
        check(out)
        receipt = json.loads((out/cad_slip.REPORT).read_text())
        self.assertGreater(receipt["eligible_nodes"],0)
        self.assertTrue((out/cad_slip.BEFORE).is_file())
        cfg["geometry"]["surface_slip"]["surfaces"] = [9999]
        recipe.write_text(json.dumps(cfg))
        rejected = self.root/"rejected"
        with self.assertRaisesRegex(ValueError,"exterior CAD face"):
            build(recipe,rejected)
        self.assertFalse(rejected.exists())
        cfg["geometry"]["surface_slip"]["surfaces"] = [self.face]
        cfg["meshopt"] = {"method":"laplace"}
        recipe.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError,"without subsequent"):
            build(recipe,rejected)
        self.assertFalse(rejected.exists())


if __name__ == "__main__":
    unittest.main()
