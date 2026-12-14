import unittest
from importlib.util import find_spec
import numpy as np
from eonmesh.dual_momentum_projection import correct_dual_momentum


@unittest.skipUnless(find_spec('scipy'),'requires sparse solve')
class DualMomentumTests(unittest.TestCase):
    def setUp(self):
        x=np.vstack((np.zeros(3),np.eye(3),[.25,.25,.25]))
        t=np.array([[4,1,2,3],[0,4,2,3],[0,1,4,3],[0,1,2,4]])
        c=t[0];k=len(x);x=np.vstack((x,x[c].mean(0)))
        self.x=x;self.t=np.vstack((t[1:],[[k,c[1],c[2],c[3]],[c[0],k,c[2],c[3]],
                                      [c[0],c[1],k,c[3]],[c[0],c[1],c[2],k]]))
        self.u=np.random.default_rng(5805).normal(size=x.shape)

    def volumes(self,x):
        t=self.t;return np.linalg.det(x[t[:,1:]]-x[t[:,:1]])/6

    def test_near_dependent_two_rows_and_minimum(self):
        x=self.x.copy();x[5,0]+=1e-6
        V=np.stack((self.volumes(self.x),self.volumes(x)))
        wanted=self.u.copy();wanted[4:]+=[[.01,.02,.03],[-.02,.01,.04]]
        req=V@wanted[self.t].mean(1);scale=V@np.abs(wanted[self.t]).mean(1)
        out,report=correct_dual_momentum(self.x,x,self.t,self.u,req,scale)
        self.assertEqual(report['rank'],2)
        np.testing.assert_array_equal(out[:4],self.u[:4])
        np.testing.assert_allclose(out,wanted,rtol=0,atol=2e-8)
        np.testing.assert_allclose(V@out[self.t].mean(1),req,rtol=1e-12,atol=1e-14)

    def test_dependent_compatible_and_incompatible(self):
        V=self.volumes(self.x);wanted=self.u.copy();wanted[4:]+=.05
        req=V@wanted[self.t].mean(1);scale=V@np.abs(wanted[self.t]).mean(1)
        out,report=correct_dual_momentum(self.x,self.x,self.t,self.u,
                                       np.stack((req,req)),np.stack((scale,scale)))
        self.assertEqual(report['rank'],1)
        np.testing.assert_allclose(V@out[self.t].mean(1),req,atol=1e-14)
        np.testing.assert_array_equal(out[:4],self.u[:4])
        bad=np.stack((req,req+[.001,0,0]));big=np.stack((scale,scale+.01))
        with self.assertRaisesRegex(ValueError,'incompatible dual'):
            correct_dual_momentum(self.x,self.x,self.t,self.u,bad,big)

    def test_no_free_nodes(self):
        x=self.x[:4];t=np.array([[0,1,2,3]]);u=self.u[:4];m=u.mean(0)/6;s=np.abs(u).mean(0)/6
        out,r=correct_dual_momentum(x,x,t,u,np.stack((m,m)),np.stack((s,s)))
        self.assertEqual(r['rank'],0);np.testing.assert_array_equal(out,u)
        with self.assertRaisesRegex(ValueError,'incompatible dual'):
            correct_dual_momentum(x,x,t,u,np.stack((m,m+.01)),np.stack((s,s+.02)))

    def test_invalid_scale_rejected(self):
        with self.assertRaisesRegex(ValueError,'source momentum scale'):
            correct_dual_momentum(self.x,self.x,self.t,self.u,np.ones((2,3)),np.zeros((2,3)))

if __name__=='__main__':unittest.main()
