"""Independent analytic nonnested overlap, signed conservation and bundle checks."""
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import bundle, conservative_remap as remap
from eonmesh.config import load_json
from eonmesh.quality import analyze


def split(fraction, regions=(10,10)):
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[fraction,0.,0.]])
    t=np.array([[0,4,2,3],[4,1,2,3]])
    return x,t,np.asarray(regions,dtype=int)


@unittest.skipUnless(find_spec("scipy"),"install eonmesh[dissection]")
class NonnestedRemap(unittest.TestCase):
    def test_analytic_intersections(self):
        x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        self.assertAlmostEqual(remap.intersection_volume(x,x),1/6,places=14)
        self.assertAlmostEqual(remap.intersection_volume(x,x*.2),.2**3/6,places=14)
        self.assertAlmostEqual(remap.intersection_volume(x,x+[.5,0,0]),.5**3/6,places=14)
        self.assertEqual(remap.intersection_volume(x,x+[1.,0,0]),0.)
        self.assertEqual(remap.intersection_volume(x,x+[2.,0,0]),0.)

    def test_exact_fallback_analytic_and_cross_mass(self):
        from scipy.spatial import QhullError
        from eonmesh import p1_projection as p1
        from eonmesh.exact_overlap import intersection
        x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        with patch("scipy.spatial.ConvexHull", side_effect=QhullError("forced precision error")):
            for y,expected in ((x,1/6),(x*.25,.25**3/6),(x+[.5,0,0],.5**3/6)):
                with self.subTest(expected=expected):
                    self.assertAlmostEqual(remap.intersection_volume(x,y)/expected,1.,places=13)
                    pieces,w,_,_=remap.intersection_subtetrahedra(x,y)
                    self.assertEqual(pieces.shape,(len(w),4,3))
                    np.testing.assert_allclose(w.sum(),expected,rtol=1e-13)
                    np.testing.assert_allclose(p1.cross_mass(x,y).sum(),expected,rtol=1e-13)
            np.testing.assert_allclose(p1.cross_mass(x,x),(np.ones((4,4))+np.eye(4))/120,rtol=1e-13)
        # Exact touching face (overlapping AABBs) must not create volume.
        other=np.vstack((x[1:],np.ones(3)))
        self.assertIsNone(intersection(x,other,np.zeros(3),1.))

    def test_archived_current_slivers_fallback(self):
        from scipy.spatial import QhullError
        from eonmesh import p1_projection as p1
        fixture=Path(__file__).resolve().parent/"fixtures"/"mesh59-current-pairs.json"
        cases=json.loads(fixture.read_text(encoding="utf-8"))
        self.assertEqual(cases["source_artifact"],16716964797)
        # Force the fallback to make regression coverage independent of
        # SciPy/Qhull version and floating reduction order.
        with patch("scipy.spatial.ConvexHull", side_effect=QhullError("forced precision error")):
            for case in cases["pairs"]:
                with self.subTest(level=case["level"],source=case["source_fluid_cell"]):
                    x,y=np.array(case["left"]),np.array(case["right"])
                    expected=case["volume"]
                    v=remap.intersection_volume(x,y)
                    np.testing.assert_allclose(v,expected,rtol=1e-13,atol=0)
                    _,w,_,_=remap.intersection_subtetrahedra(x,y)
                    self.assertTrue(np.all(w>0))
                    np.testing.assert_allclose(w.sum(),v,rtol=1e-13,atol=0)
                    block=p1.cross_mass(x,y)
                    np.testing.assert_allclose(block.sum(),v,rtol=1e-13,atol=0)
                    np.testing.assert_allclose(block,p1.cross_mass(y,x).T,rtol=1e-9,atol=v*1e-13)
                    self.assertTrue(np.all(block>=-2e-10*v))

    def test_successful_hull_with_inconsistent_subdivision_retries(self):
        from types import SimpleNamespace
        from scipy.spatial import ConvexHull
        from eonmesh import exact_overlap, p1_projection as p1
        x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])

        def bad_hull(points):
            hull=ConvexHull(points)
            # Normal return, but a demonstrably inconsistent volume.
            return SimpleNamespace(volume=hull.volume*(1+1e-5),simplices=hull.simplices)

        with patch("scipy.spatial.ConvexHull",side_effect=bad_hull):
            with patch.object(exact_overlap,"intersection",wraps=exact_overlap.intersection) as fallback:
                np.testing.assert_allclose(remap.intersection_volume(x,x),1/6,rtol=1e-13)
                _,weights,_,_=remap.intersection_subtetrahedra(x,x)
                np.testing.assert_allclose(weights.sum(),1/6,rtol=1e-13)
                np.testing.assert_allclose(p1.cross_mass(x,x),(np.ones((4,4))+np.eye(4))/120,rtol=1e-13)
                self.assertEqual(fallback.call_count,3)

    def test_archived_successful_hull_subdivision_failure(self):
        from eonmesh import p1_projection as p1
        fixture=Path(__file__).resolve().parent/"fixtures"/"mesh59-current-pairs.json"
        case=json.loads(fixture.read_text(encoding="utf-8"))["successful_hull_case"]
        x,y=np.array(case["left"]),np.array(case["right"])
        volume=remap.intersection_volume(x,y)
        block=p1.cross_mass(x,y)
        _,weights,_,_=remap.intersection_subtetrahedra(x,y)
        np.testing.assert_allclose(volume,case["volume"],rtol=2e-9,atol=0)
        np.testing.assert_allclose(block.sum(),volume,rtol=2e-10,atol=0)
        np.testing.assert_allclose(weights.sum(),volume,rtol=2e-10,atol=0)
        np.testing.assert_allclose(block,p1.cross_mass(y,x).T,rtol=2e-8,atol=2e-12*volume)

    def test_nonnested_split_and_signed_components(self):
        old,new=split(.4),split(.6)
        overlap=remap.build_map(*old,*new)
        actual=np.zeros((2,2))
        np.add.at(actual,(overlap.target,overlap.source),overlap.volumes)
        expected=np.array([[.4,.2],[0.,.4]])/6
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-15)
        field=np.array([[2.,-3.,1.],[8.,6.,1.]])
        result,report=overlap.apply(field)
        np.testing.assert_allclose(result,[[4.,0.,1.],[8.,6.,1.]],rtol=1e-12,atol=1e-13)
        self.assertLess(report["source_max_relative_coverage_error"],1e-12)
        self.assertLess(report["target_max_relative_coverage_error"],1e-12)
        self.assertLess(report["regional_integral_relative_error"]["10"],1e-12)
        with self.assertRaises(ValueError):
            overlap.apply(np.ones(3))
        with self.assertRaisesRegex(ValueError,"pair budget"):
            remap.build_map(*old,*new,max_pairs=1)

    def test_scale_translation_and_material_rejection(self):
        old,new=split(.4),split(.6)
        old=(old[0]*.003+[.02,.03,.04],*old[1:])
        new=(new[0]*.003+[.02,.03,.04],*new[1:])
        field,_=remap.build_map(*old,*new).apply(np.array([2.,8.]))
        np.testing.assert_allclose(field,[4.,8.],rtol=1e-11)
        with self.assertRaisesRegex(ValueError,"material interface"):
            remap.build_map(*split(.4,(10,20)),*split(.6,(10,20)))
        same=remap.build_map(*split(.4,(10,20)),*split(.4,(10,20)))
        np.testing.assert_allclose(same.apply(np.array([2.,8.]))[0],[2.,8.],rtol=1e-12)
        shifted=(new[0]+[.001,0.,0.],*new[1:])
        with self.assertRaisesRegex(ValueError,"volume coverage"):
            remap.build_map(*old,*shifted)

    def test_bundle_export_and_rehashed_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            def make(name,fraction):
                x,t,r=split(fraction)
                a=analyze(x,t,r); exterior=a.neighbors<0
                npz=root/(name+".npz")
                np.savez_compressed(npz,format=np.array(1),points=x,cells=t,regions=r,
                    exterior_faces=a.faces[exterior],exterior_tags=np.full(exterior.sum(),3))
                recipe=root/(name+".json")
                bundle._write_json(recipe,{"version":1,"units":"m",
                    "geometry":{"type":"tet_mesh","path":npz.name}})
                path=root/name
                bundle.build(recipe,path)
                return path
            source,target=make("source",.4),make("target",.6)
            field=root/"source.npy";np.save(field,np.array([2.,8.]),allow_pickle=False)
            out=root/"out"
            report=remap.export(source,target,field,out)
            self.assertEqual(remap.verify(source,target,field,out),report)
            np.testing.assert_allclose(np.load(out/"field.npy",allow_pickle=False),[4.,8.])
            raw=out/"field.npy"
            np.save(raw,np.array([4.,9.]),allow_pickle=False)
            receipt=load_json(out/"remap.json")
            receipt["sha256"]["field.npy"]=bundle._hash(raw)
            bundle._write_json(out/"remap.json",receipt)
            with self.assertRaisesRegex(ValueError,"target field differs"):
                remap.verify(source,target,field,out)
            with self.assertRaises(FileExistsError):
                remap.export(source,target,field,out)


if __name__=="__main__":
    unittest.main()
