import unittest
import numpy as np
from eonmesh.state_conservation import integrals,compare
from eonmesh.refine import _children
from eonmesh.cavity import oriented


class StateIntegralTests(unittest.TestCase):
    def test_nested_deformation_and_p1_kinetic_integral(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.],[0,0,-1.]])
        t=oriented(p,[[0,1,2,3],[0,1,2,4]])
        r=np.array([10,20]);x=np.zeros((len(p),10));d=p*.1
        x[:,:3]=p@np.array([[.1,.2,0],[0,.3,0],[.4,0,.2]])
        x[:,4:7]=d;x[:,7:10]=x[:,:3]
        cfg={"fluid_density":2.,"solid_density":3.,"young":100.,"poisson":.3}
        before=integrals(p,t,r,x,d,**cfg)
        q=np.vstack((p,(p[0]+p[1])*.5));c=_children(t,(0,1),len(p));s=np.repeat(r,2)
        xx=np.vstack((x,.5*x[0]+.5*x[1]));dd=np.vstack((d,.5*d[0]+.5*d[1]))
        after=integrals(q,c,s,xx,dd,**cfg)
        compare(before,after)
        self.assertAlmostEqual(before["fluid"]["current_volume"],1.1**3/6)
        self.assertAlmostEqual(before["fluid"]["mass"],2*1.1**3/6)
        self.assertAlmostEqual(before["solid"]["mass"],.5)
        self.assertGreater(before["solid"]["strain_energy"],0)
        xx[-1,:3]+=1
        with self.assertRaisesRegex(ValueError,"integral changed"):
            compare(before,integrals(q,c,s,xx,dd,**cfg))
