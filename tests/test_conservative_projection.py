import unittest
from importlib.util import find_spec
import numpy as np
from eonmesh.conservative_projection import project
from eonmesh.conservative_remap import intersection_volume,intersection_subtetrahedra
from eonmesh.quality import _metrics
from eonmesh.cavity import oriented

# Two distinct body diagonals of the same cube: neither mesh is nested.
P=np.array([[x,y,z] for x in (0.,1.) for y in (0.,1.) for z in (0.,1.)])
T=oriented(P,[[0,4,6,7],[0,6,2,7],[0,2,3,7],[0,3,1,7],[0,1,5,7],[0,5,4,7]])
U=oriented(P,np.asarray(T)^4)


@unittest.skipUnless(find_spec("scipy"),"requires SciPy intersection hull and mass solve")
class ConservativeProjectionTests(unittest.TestCase):
    def test_shared_hull_volume_and_pieces(self):
        a=P[T[0]];b=a*.5+a[0]*.5
        pieces,vol,origin,scale=intersection_subtetrahedra(a,b)
        self.assertGreater(len(vol),0)
        self.assertAlmostEqual(vol.sum(),intersection_volume(a,b),places=14)
        self.assertAlmostEqual(vol.sum(),1/48,places=14)

    def test_nonnested_affine_and_vector(self):
        values=np.column_stack((1+P@np.array([1.,2.,3.]),2-P[:,1],-P[:,0]+P[:,2]))
        actual,receipt=project(P,T,P,U,values)
        self.assertGreater(receipt["intersection_pairs"],len(T))
        np.testing.assert_allclose(actual,values,rtol=1e-11,atol=1e-11)
        self.assertLess(max(receipt["integral_absolute_error"]),1e-11)
        self.assertLess(receipt["max_source_coverage_relative_error"],1e-10)
        self.assertLess(receipt["max_target_coverage_relative_error"],1e-10)

    def test_p0_nonuniform_exact_integral_and_constant(self):
        v=np.array([1.,-2.,3.,4.,-5.,6.])
        q,receipt=project(P,T,P,U,v,{"degree":0})
        va,_=_metrics(P,T);vb,_=_metrics(P,U)
        self.assertAlmostEqual(va@v,vb@q,places=12)
        self.assertTrue(np.all(q>=v.min()-1e-12) and np.all(q<=v.max()+1e-12))
        np.testing.assert_allclose(project(P,T,P,U,np.ones(6)*3,{"degree":0})[0],3,atol=1e-11)

    def test_nonlinear_nodal_data_preserves_signed_integral(self):
        v=P[:,0]*P[:,1]+P[:,2]*P[:,1]-P[:,0]
        q,receipt=project(P,T,P,U,v)
        va,_=_metrics(P,T);vb,_=_metrics(P,U)
        self.assertAlmostEqual(va@v[T].mean(axis=1),vb@q[U].mean(axis=1),places=12)
        self.assertGreater(np.max(np.abs(q-v)),1e-6)

    def test_incomplete_domain_and_work_cap_rejected(self):
        with self.assertRaisesRegex(ValueError,"coverage"):
            project(P,T,P+np.array([.1,0,0]),U,np.ones(8))
        with self.assertRaisesRegex(ValueError,"budget"):
            project(P,T,P,U,np.ones(8),{"max_pair_checks":1})
