import unittest
import numpy as np

from eonmesh.distributed import _route,_groups,_physical
from eonmesh.quality import _OUTWARD


class DistributedLocalTests(unittest.TestCase):
    def test_route_is_order_independent_and_groups_exact(self):
        keys=np.array([[1,2,3],[2**40,2**40+1,2**40+2],[1,2,3],[1,3,4]],dtype=np.int64)
        for n in (1,2,4,7):
            x=_route(keys,n)
            self.assertTrue(np.all((x>=0)&(x<n)))
            self.assertEqual(x[0],x[2])
            np.testing.assert_array_equal(_route(keys[::-1],n),x[::-1])
        rows=np.column_stack((keys,np.arange(4)))
        q,start,count=_groups(rows,3)
        np.testing.assert_array_equal(count,[2,1,1])

    def test_boundary_orientation_gate(self):
        cell=np.array([[1,2,3,4]])
        rows=np.column_stack((np.arange(1,5),cell[:,_OUTWARD].reshape(-1,3),
                              np.full(4,3),np.zeros(4),np.ones(4),np.zeros(4),np.full(4,10))).astype(np.int64)
        d={"own":np.array([0]),"cells":cell,"regions":np.array([10]),"cell_ids":np.array([1]),"boundary":rows}
        adj=np.tile([0,-1,0],(1,4,1))
        np.testing.assert_array_equal(_physical(d,0,adj),rows)
        rows[0,[1,2]]=rows[0,[2,1]]
        with self.assertRaisesRegex(ValueError,"orientation"):
            _physical(d,0,adj)
