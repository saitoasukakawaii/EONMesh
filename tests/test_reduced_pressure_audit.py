import unittest
import numpy as np
from eonmesh.reduced_pressure_audit import (momentum_rows,constant_pressure_action,
                                         gauge_diagnostic,conforming_rows,conforming_alias)

class ReducedPressureAuditTests(unittest.TestCase):
    def setUp(self):
        self.x=np.vstack((np.zeros(3),np.eye(3)))
        self.t=np.array([[0,1,2,3]])
        self.f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        self.tags=np.array([3,1,2,2])
        self.z=np.zeros_like(self.x)
        self.cfg=dict(density=1.3,viscosity=.7,tau=.05)

    def eval(self,p,loads,**kw):
        return momentum_rows(self.x,self.t,kw.get('u',self.z),p,kw.get('ud',self.z),
            kw.get('w',self.z),self.f,self.tags,loads,**self.cfg)

    def test_constant_pressure_and_natural_traction(self):
        p=np.full(4,2.)
        base=self.eval(p,{1:2.,2:2.,3:2.})
        np.testing.assert_allclose(base['momentum'],0.,atol=1e-15)
        np.testing.assert_allclose(base['pressure_rows'],0.,atol=1e-15)
        # A fixed natural pressure is not a nodal Dirichlet pressure.
        out=self.eval(p+1,{1:2.,2:2.,3:2.})
        action=constant_pressure_action(self.x,self.t)
        np.testing.assert_allclose(out['momentum'],action,atol=1e-15)
        self.assertGreater(np.linalg.norm(action),0.)
        g=gauge_diagnostic(out['momentum'],action,np.arange(4))
        self.assertAlmostEqual(g['constant_shift'],-1.)
        self.assertLess(g['pure_free_residual_best_max'],1e-15)

    def test_affine_viscous_and_inertial_terms(self):
        u=self.x*np.array([2.,3.,4.]);ud=np.tile([1.,2.,3.],(4,1));p=np.zeros(4)
        out=self.eval(p,{},u=u,ud=ud,w=u)
        g=np.vstack((-np.ones(3),np.eye(3)));V=1/6
        np.testing.assert_allclose(out['viscous'],V*.7*(g@np.diag([4.,6.,8.])),atol=1e-14)
        np.testing.assert_allclose(out['inertia_advection'],np.tile(V*1.3*ud[0]/4,(4,1)),atol=1e-14)
        np.testing.assert_array_equal(out['supg'],0.)

    def test_pressure_roles_and_slot_alias(self):
        r=conforming_rows(self.t,self.f,self.tags,np.array([1,2,3]),inlet_tag=1,pressure_tags=[2])
        np.testing.assert_array_equal(r['pressure'],np.arange(4))
        a=conforming_alias(5,np.arange(4),np.array([1,2,3,4]),r,np.array([1,2,3]),np.arange(4))
        np.testing.assert_array_equal(a[:4,3],np.array([3,13,23,33]))
        np.testing.assert_array_equal(a[1:4,:3],-1)
        np.testing.assert_array_equal(a[4,7:10],[47,48,49])
        with self.assertRaisesRegex(ValueError,'cap constraints'):
            conforming_rows(self.t,self.f,self.tags,np.array([1,2]),inlet_tag=1,pressure_tags=[2])

    def test_invalid_boundary_rejected(self):
        with self.assertRaisesRegex(ValueError,'complete fluid boundary'):
            momentum_rows(self.x,self.t,self.z,np.zeros(4),self.z,self.z,self.f[:-1],self.tags[:-1],{},**self.cfg)

if __name__=='__main__':unittest.main()
