import unittest
import numpy as np
from eonmesh.distributed_rebalance import morton,settings


class RebalanceTests(unittest.TestCase):
    def test_morton_identity_and_flat_axis(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[1.,1.,0]])
        keys=morton(p,np.zeros(3),np.array([1.,1.,0]))
        self.assertEqual(keys[0],0)
        self.assertEqual(len(np.unique(keys)),4)
        np.testing.assert_array_equal(morton(p[::-1],np.zeros(3),[1.,1.,0]),keys[::-1])
        self.assertTrue(np.all(keys>=0))
        with self.assertRaises(ValueError):settings({"region_weights":{"10":0,"20":1}})
