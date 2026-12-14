"""Exact dyadic separating-axis certificates before rational enumeration."""
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh import exact_overlap as exact


class ExactSeparation(unittest.TestCase):
    def test_edge_cross_axis_required(self):
        a = np.array([[4.,-1.,-4.],[3.,-2.,-1.],[3.,2.,-1.],[1.,4.,4.]])
        b = np.array([[0.,4.,0.],[3.,-3.,4.],[-2.,4.,2.],[0.,2.,0.]])
        self.assertTrue(np.all(np.minimum(a.max(0),b.max(0)) > np.maximum(a.min(0),b.min(0))))
        for scale in (2.**-50,1.,2.**50):
            x,y=(scale*(v+[8.,-16.,32.]) for v in (a,b))
            ai,bi=exact._integer_vertices(x,y)
            pa,pb=exact._halfspaces(ai),exact._halfspaces(bi)
            self.assertFalse(any(all(exact._dot(n,p)>=d for p in bi) for n,d in pa))
            self.assertFalse(any(all(exact._dot(n,p)>=d for p in ai) for n,d in pb))
            origin=np.minimum(x.min(0),y.min(0))
            length=float((np.maximum(x.max(0),y.max(0))-origin).max())
            with patch.object(exact,"combinations",side_effect=AssertionError("enumerated separated pair")):
                self.assertIsNone(exact.intersection(x,y,origin,length))
                self.assertIsNone(exact.intersection(y,x,origin,length))

    def test_contact_gap_and_tiny_positive_intersection(self):
        x=np.vstack((np.zeros(3),np.eye(3)))
        y=np.vstack((x[1:],np.ones(3)))
        d=2.**-43
        self.assertTrue(exact._separated_integer(x,y))
        self.assertTrue(exact._separated_integer(x,y+d))
        self.assertFalse(exact._separated_integer(x,y-d))
        self.assertFalse(exact._separated_integer(x,x+[1-d,0.,0.]))
        self.assertFalse(exact._separated_integer(x,x))
        for a,b in ((x,y-d),(y-d,x)):
            origin=np.minimum(a.min(0),b.min(0))
            length=float((np.maximum(a.max(0),b.max(0))-origin).max())
            self.assertGreater(exact.intersection(a,b,origin,length)[-1],0.)
        b=x+[1-d,0.,0.]
        volume=exact.intersection(x,b,np.zeros(3),2.)[-1]
        np.testing.assert_allclose(volume,d**3/6,rtol=1e-13,atol=0)

    def test_degenerate_inputs_are_not_silently_rejected(self):
        x=np.vstack((np.zeros(3),np.eye(3)))
        y=x.copy(); y[3]=y[2]
        for a,b in ((x,y),(y,x)):
            with self.assertRaisesRegex(ValueError,"degenerate"):
                exact.intersection(a,b,np.zeros(3),1.)

if __name__ == "__main__":
    unittest.main()
