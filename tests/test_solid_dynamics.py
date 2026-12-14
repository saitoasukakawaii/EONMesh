import unittest
import numpy as np
from eonmesh.solid_dynamics import solid_rows, history_rows


class SolidDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0.,0.,0.],[1.,.1,0.],[.2,1.,.1],[.1,.2,1.]])
        self.t=np.array([[0,1,2,3]])
        self.cfg=dict(young=100.,poisson=.3,density=1.2)
        self.z=np.zeros_like(self.x)

    def rows(self,d,v=None,a=None,**kwargs):
        return solid_rows(self.x,self.t,d,self.z if v is None else v,
                          self.z if a is None else a,**self.cfg,**kwargs)

    def test_zero_and_translation(self):
        for law in ('linear','neo_hookean'):
            r=self.rows(np.tile([.1,.2,-.3],(4,1)),law=law)
            np.testing.assert_array_equal(r['residual'],0.)
            np.testing.assert_array_equal(r['cell_J'],1.)

    def test_affine_piola_and_consistent_mass(self):
        H=np.array([[.02,.03,-.01],[.04,-.01,.02],[0.,.01,.04]])
        d=self.x@H.T;a=np.arange(12).reshape(4,3)*.03;v=a*.5
        r=self.rows(d,v,a);F=np.eye(3)+H;J=np.linalg.det(F)
        mu=self.cfg['young']/2.6;lam=100*.3/(1.3*.4)
        P=mu*F+(lam*np.log(J)-mu)*np.linalg.inv(F).T
        np.testing.assert_allclose(r['first_piola'][0],P,rtol=1e-12,atol=1e-13)
        V=r['cell_reference_volume'][0];M=1.2*V*(np.ones((4,4))+np.eye(4))/20
        np.testing.assert_allclose(r['inertia'],M@a,atol=1e-15)
        np.testing.assert_allclose(r['cell_kinetic_energy'][0],.5*np.sum(v*(M@v)),atol=1e-15)
        np.testing.assert_allclose(r['internal'].sum(0),0.,atol=1e-14)
        s=self.rows(d,law='linear');np.testing.assert_allclose(s['first_piola'][0],mu*(H+H.T)+lam*np.trace(H)*np.eye(3),atol=1e-13)

    def test_tiny_gradient_not_cancelled(self):
        H=1e-16*np.eye(3);r=self.rows(self.x@H.T)
        mu=100/2.6;lam=100*.3/(1.3*.4)
        np.testing.assert_allclose(r['first_piola'][0],(2*mu+3*lam)*H,rtol=1e-12,atol=1e-28)

    def test_be_and_variable_bdf2_kinematic_map(self):
        D=self.x*.02
        # Quadratic displacement; velocity is its exact derivative for BDF2.
        r=history_rows(self.x,self.t,.35**2*D,.7*D,.2**2*D,.4*D,.15,
                       older_displacement=.1**2*D,older_velocity=.2*D,previous_dt=.1,**self.cfg)
        self.assertEqual(r['time_order'],2)
        np.testing.assert_allclose(r['kinematic_residual'],0.,atol=1e-16)
        np.testing.assert_allclose(r['acceleration'],2*D,atol=1e-16)
        be=history_rows(self.x,self.t,.1*D,D,self.z,D,.1,**self.cfg)
        self.assertEqual(be['time_order'],1);np.testing.assert_allclose(be['kinematic_residual'],0.,atol=1e-16)
        with self.assertRaisesRegex(ValueError,'older history'):
            history_rows(self.x,self.t,.1*D,D,self.z,D,.1,previous_dt=.1,**self.cfg)

    def test_invalid_deformation_and_material(self):
        with self.assertRaisesRegex(ValueError,'deformation Jacobian'):self.rows(-2*self.x)
        with self.assertRaises(ValueError):self.rows(self.z,law='nhk_m94')
        with self.assertRaises(ValueError):solid_rows(self.x,self.t,self.z,self.z,self.z,young=100.,poisson=.5,density=1.)
        with self.assertRaises(ValueError):solid_rows(self.x,self.t[:,[1,0,2,3]],self.z,self.z,self.z,**self.cfg)


if __name__=='__main__':unittest.main()
