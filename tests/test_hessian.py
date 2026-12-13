import unittest
import numpy as np
from eonmesh.hessian import recover,metric,edge_scores
from tests.benchmark_large_mesh import grid

CFG={"min_size_m":.02,"max_size_m":.5,"interpolation_tolerance":.002,
     "rings":5,"min_neighbors":12,"max_size_ratio":10.}


class HessianTests(unittest.TestCase):
    def test_quadratic_and_affine_exact(self):
        p,t=grid(4)
        H0=np.array([[4.,2.,-1.],[2.,-6.,3.],[-1.,3.,8.]])
        u=.5*np.einsum("ni,ij,nj->n",p,H0,p)+p@np.array([1.,2.,3.])+7
        H,fit=recover(p,t,u,CFG)
        np.testing.assert_allclose(H,np.broadcast_to(H0,H.shape),rtol=1e-10,atol=1e-10)
        self.assertLess(fit["max_weighted_fit_residual"],1e-10)
        M=metric(H,CFG);e=np.linalg.eigvalsh(M)
        self.assertGreater(e.min(),0)
        self.assertTrue(np.all(e[:,-1]/e[:,0]<=100*(1+1e-10)))
        self.assertTrue(np.all(edge_scores(p,t,M)>0))
        H,_=recover(p,t,2+p@np.array([1.,-3.,2.]),CFG)
        np.testing.assert_allclose(H,0,atol=1e-10)
        np.testing.assert_allclose(metric(H,CFG),np.broadcast_to(4*np.eye(3),H.shape),atol=1e-10)

    def test_rank_deficient_patch_rejected(self):
        p,t=grid(1)
        with self.assertRaisesRegex(ValueError,"rank-deficient"):
            recover(p,t,np.sum(p*p,axis=1),CFG)
