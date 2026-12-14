import unittest
import numpy as np
from eonmesh.native_state import _rcr_ports,_rcr_outlets

class RcrPortTransferTests(unittest.TestCase):
    def test_sorted_exact_tag_contract(self):
        np.testing.assert_array_equal(_rcr_ports([2,.1,4,.2],2),[2,.1,4,.2])
        for x in ([4,.1,2,.2],[2,.1,2,.2],[2.1,.1,4,.2],[-2,.1,4,.2],
                  [2,np.nan,4,.2],[2,.1],[2**31,.1,4,.2]):
            with self.assertRaises(ValueError):_rcr_ports(x,2)

    def test_physical_outlet_subset_contract(self):
        np.testing.assert_array_equal(_rcr_outlets([2,.1,101,.2],2,[1,2,3,11,12,14,101,102]),
                                      [2,.1,101,.2])
        for ports in ([1,.1,101,.2],[2,.1,14,.2],[2,.1,103,.2]):
            with self.subTest(ports=ports), self.assertRaisesRegex(ValueError,"absent from physical outlets"):
                _rcr_outlets(ports,2,[1,2,3,11,12,14,101,102])
