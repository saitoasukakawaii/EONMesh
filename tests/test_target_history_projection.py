import unittest
from importlib.util import find_spec
import numpy as np
from eonmesh.target_history_projection import correct_momentum, project_three_layers

@unittest.skipUnless(find_spec('scipy'),'requires sparse solve')
class JointHistoryTests(unittest.TestCase):
    def setUp(self):
        self.x=np.vstack((np.zeros(3),np.eye(3),[.25,.25,.25]))
        self.t=np.array([[4,1,2,3],[0,4,2,3],[0,1,4,3],[0,1,2,4]])
        self.r=np.full(4,10)
    def test_three_layers_recover_uniform_velocity_and_rate(self):
        def layer(time):
            a=np.zeros((5,10));a[:,:3]=time**2*np.array([.2,-.1,.4]);a[4,:3]+=[.2,.1,-.15]
            a[:,3]=np.arange(5);return a
        t=dict(physical=layer(.35),previous_physical=layer(.2),solid_displacement=np.zeros((5,3)),previous_displacement=np.zeros((5,3)))
        o=dict(physical=layer(.1),solid_displacement=np.zeros((5,3)))
        before={k:v.copy() for k,v in t.items()};old={k:v.copy() for k,v in o.items()}
        req=np.array([z*z*np.array([.2,-.1,.4])/6 for z in (.35,.2,.1)])
        out,older,rate,report=project_three_layers(self.x,self.t,self.r,t,o,req,abs(req),.15,.1,density=1.3,tau=.05)
        for layer,z in zip((out['physical'],out['previous_physical'],older['physical']),(.35,.2,.1)):
            np.testing.assert_allclose(layer[:,:3],np.tile(z*z*np.array([.2,-.1,.4]),(5,1)),atol=1e-14)
        np.testing.assert_allclose(rate[:,:3],np.tile(.7*np.array([.2,-.1,.4]),(5,1)),atol=1e-14)
        for k in t:np.testing.assert_array_equal(t[k],before[k])
        for k in o:np.testing.assert_array_equal(o[k],old[k])
        self.assertLess(report['pressure']['residual_after'],1e-12)
    def test_no_free_nodes_incompatible(self):
        with self.assertRaisesRegex(ValueError,'incompatible'):
            correct_momentum(self.x[:4],np.array([[0,1,2,3]]),np.zeros((4,3)),[1,0,0],[1,0,0])
    def test_independent_dense_kkt(self):
        x=np.vstack((self.x,[.25,.25,.5]));t=self.t.copy()
        # split one tetra along its centroid, preserving original boundary
        c=t[0];x[-1]=x[c].mean(axis=0);k=len(x)-1
        t=np.vstack((t[1:],[[k,c[1],c[2],c[3]],[c[0],k,c[2],c[3]],[c[0],c[1],k,c[3]],[c[0],c[1],c[2],k]]))
        V=np.linalg.det(x[t[:,1:]]-x[t[:,:1]])/6
        u=np.random.default_rng(5802).normal(size=x.shape);p=V@u[t].mean(1)+[.01,.02,.03]
        out,_=correct_momentum(x,t,u,p,np.abs(p)+1)
        M=np.zeros((len(x),len(x)))
        for c,v in zip(t,V):M[np.ix_(c,c)]+=v*(np.ones((4,4))+np.eye(4))/20
        D=M.sum(1);free=np.array([4,5]);K=np.block([[M[np.ix_(free,free)],D[free,None]],[D[None,free],np.zeros((1,1))]])
        sol=np.linalg.solve(K,np.vstack((np.zeros((2,3)),p-D@u)))
        np.testing.assert_allclose(out[free]-u[free],sol[:-1],atol=1e-13)
    def test_invalid_momentum_scale_rejected(self):
        with self.assertRaisesRegex(ValueError,'source momentum'):
            correct_momentum(self.x,self.t,np.zeros_like(self.x),[1,0,0],[0,0,0])

if __name__=='__main__':unittest.main()
