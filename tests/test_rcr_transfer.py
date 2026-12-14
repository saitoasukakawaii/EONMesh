import unittest
import numpy as np
from eonmesh.native_state import _rcr_ports

class RcrPortTransferTests(unittest.TestCase):
    def test_sorted_exact_tag_contract(self):
        np.testing.assert_array_equal(_rcr_ports([2,.1,4,.2],2),[2,.1,4,.2])
        for x in ([4,.1,2,.2],[2,.1,2,.2],[2.1,.1,4,.2],[-2,.1,4,.2],
                  [2,np.nan,4,.2],[2,.1],[2**31,.1,4,.2]):
            with self.assertRaises(ValueError):_rcr_ports(x,2)
