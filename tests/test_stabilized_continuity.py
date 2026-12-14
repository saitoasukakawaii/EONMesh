import unittest
import numpy as np

from eonmesh import stabilized_continuity as sc


class StabilizedContinuityTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        self.t=np.array([[0,1,2,3]])
        self.u=self.x*np.array([2.,3.,4.])
        self.p=self.x@np.array([5.,-2.,1.])
        self.rate=np.tile([1.,2.,3.],(4,1))
        self.w=self.x.copy()

    def evaluate(self,**kwargs):
        controls=dict(density=2.,tau=.05);controls.update(kwargs)
        return sc.pressure_rows(self.x,self.t,self.u,self.p,self.rate,self.w,**controls)

    def test_affine_cell_exact_integrals(self):
        r=self.evaluate()
        V=1/6
        g=np.array([[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        np.testing.assert_allclose(r["galerkin"],np.full(4,V*9/4),rtol=0,atol=1e-14)
        # Independent affine oracle: rho*du/dt, rho*grad(u)*(u-w),
        # and grad(p) each have these exact cell means.
        for key,strong in (("pspg_inertia",[2.,4.,6.]),
                           ("pspg_advection",[1.,3.,6.]),
                           ("pspg_pressure",[5.,-2.,1.])):
            np.testing.assert_allclose(r[key],V*.05*(g@strong),rtol=0,atol=1e-14)
        np.testing.assert_allclose(r["pspg"],V*.05*(g@np.array([8.,5.,13.])),atol=1e-14)
        np.testing.assert_allclose(r["residual"],r["galerkin"]+r["pspg"],atol=1e-14)
        self.assertAlmostEqual(float(r["pspg"].sum()),0.,places=14)

    def test_pressure_gauge_permutation_and_stokes_limit(self):
        ref=self.evaluate()
        self.t=np.array([[1,2,0,3]]) # even vertex permutation
        self.p+=13.
        got=self.evaluate(tau=np.array([.05]))
        for k in ref:np.testing.assert_allclose(got[k],ref[k],atol=1e-13)
        no_convection=self.evaluate(convection=False)
        np.testing.assert_array_equal(no_convection["pspg_advection"],0.)
        unstabilized=self.evaluate(tau=0.)
        np.testing.assert_array_equal(unstabilized["pspg"],0.)
        np.testing.assert_array_equal(unstabilized["residual"],unstabilized["galerkin"])

    def test_bdf_history_map(self):
        # Variable-step BDF2 differentiates a quadratic exactly.
        rate,order=sc.bdf_rate(np.array([.6**2]),np.array([.5**2]),.1,
                              older=np.array([.35**2]),previous_dt=.15)
        self.assertEqual(order,2)
        np.testing.assert_allclose(rate,[1.2],rtol=0,atol=1e-14)
        rate,order=sc.bdf_rate([.6],[.5],.1)
        self.assertEqual(order,1)
        np.testing.assert_allclose(rate,[1.],atol=1e-14)
        for controls in (dict(previous_dt=.1),dict(previous_dt=.01,older=[0.])):
            with self.assertRaises(ValueError):sc.bdf_rate([1.],[0.],.1,**controls)

    def test_invalid_geometry_and_history(self):
        for tau in (-1.,float("nan"),True,[.1,.2]):
            with self.assertRaises(ValueError):self.evaluate(tau=tau)
        self.t=np.array([[1,0,2,3]])
        with self.assertRaisesRegex(ValueError,"volume"):self.evaluate()
