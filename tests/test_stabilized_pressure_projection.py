import unittest
from importlib.util import find_spec

import numpy as np

from eonmesh.stabilized_continuity import pressure_rows
from eonmesh.stabilized_pressure_projection import project_pressure, PressureCompatibilityError


@unittest.skipUnless(find_spec("scipy"), "requires sparse solve")
class PressureProjectionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.,0.,0.],[1.,.1,0.],[.2,1.,.1],[.1,.2,1.],[-.1,.1,-.8]])
        self.t = np.array([[0,1,2,3],[0,2,1,4]])
        self.u = self.x @ np.diag([2.,-1.,-1.])
        self.p = np.array([1.,-2.,3.,4.,-5.])
        self.rate = np.tile([.2,-.1,.4], (len(self.x),1))
        self.w = self.u.copy()
        self.cfg = dict(density=1.3, tau=np.array([.03,.07]))

    def project(self, **kwargs):
        args = dict(current=self.x,cells=self.t,velocity=self.u,pressure=self.p,
                    velocity_rate=self.rate,mesh_velocity=self.w,**self.cfg)
        args.update(kwargs)
        return project_pressure(**args)

    def test_affine_oracle_and_immutable_inputs(self):
        old = self.p.copy()
        result, report = self.project()
        volume = np.linalg.det(self.x[self.t[:,1:]]-self.x[self.t[:,:1]])/6
        lump = np.bincount(self.t.ravel(),weights=np.repeat(volume/4,4),minlength=len(self.x))
        expected = -self.cfg["density"]*(self.x@self.rate[0])
        expected += lump@(old-expected)/lump.sum()
        np.testing.assert_allclose(result,expected,rtol=1e-12,atol=1e-13)
        np.testing.assert_array_equal(self.p,old)
        self.assertLess(report["residual_after"],1e-13)
        self.assertGreater(report["residual_before"],1e-3)
        self.assertLess(report["gauge_error"],1e-13)

    def test_nonlinear_advection_and_independent_dense_oracle(self):
        from eonmesh.stabilized_jacobian import frozen_geometry_blocks
        self.w = .3*self.u
        result, _ = self.project()
        args = (self.x,self.t,self.u,self.p,self.rate,self.w)
        base = pressure_rows(*args,**self.cfg)
        A = frozen_geometry_blocks(*args,**self.cfg)["pressure"].toarray()
        v = base["cell_volume"]
        q = np.bincount(self.t.ravel(),weights=np.repeat(v/4,4),minlength=len(self.x));q /= q.sum()
        K = np.block([[A,q[:,None]],[q[None,:],np.zeros((1,1))]])
        delta = np.linalg.solve(K,np.r_[-base["residual"],0.])[:-1]
        np.testing.assert_allclose(result,self.p+delta,rtol=1e-12,atol=1e-13)
        self.assertLess(np.max(np.abs(pressure_rows(self.x,self.t,self.u,result,self.rate,self.w,**self.cfg)["residual"])),1e-13)

    def test_gauge_and_even_permutation(self):
        reference,_ = self.project()
        out,_ = self.project(pressure=self.p+19.,cells=self.t[:,[1,2,0,3]])
        np.testing.assert_allclose(out,reference+19.,rtol=1e-12,atol=1e-12)
        out,report = self.project(pressure=reference)
        np.testing.assert_allclose(out,reference,rtol=1e-12,atol=1e-13)
        self.assertLess(report["max_pressure_correction"],1e-12)

    def test_incompatible_net_flux(self):
        with self.assertRaises(PressureCompatibilityError) as caught:
            self.project(velocity=self.x,mesh_velocity=self.x)
        self.assertGreater(abs(caught.exception.net_flux),caught.exception.limit)

    def test_reject_unqualified_cases(self):
        for tau in (0.,[.03,0.],-1.,True,float("nan")):
            with self.subTest(tau=tau),self.assertRaises(ValueError):
                self.project(tau=tau)
        x=np.vstack((self.x[:4],self.x[:4]+3.))
        t=np.array([[0,1,2,3],[4,5,6,7]])
        with self.assertRaisesRegex(ValueError,"connected"):
            project_pressure(x,t,np.zeros_like(x),np.zeros(len(x)),np.zeros_like(x),np.zeros_like(x),density=1.,tau=.05)
        with self.assertRaises(ValueError):self.project(rtol=1e-5)
        with self.assertRaises(ValueError):self.project(atol=-1.)


if __name__ == "__main__":
    unittest.main()
