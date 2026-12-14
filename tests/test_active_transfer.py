import unittest
import numpy as np
from eonmesh.native_state import _prolong_fields


class ActiveTransferTests(unittest.TestCase):
    def test_new_material_only_and_shared_slots(self):
        # Three new nodes: fluid-only, solid-only, and shared interface.
        p=np.zeros((8,3));c=np.array([[0,1,5,7],[0,2,6,7]])
        r=np.array([10,20]);edges={5:(0,1),6:(0,2),7:(0,3)}
        v=np.arange(50,dtype=float).reshape(5,10)+1
        d=np.arange(15,dtype=float).reshape(5,3)+1
        fields={"physical":v,"previous_physical":v*2,"solid_displacement":d,
                "previous_displacement":d*2,"fluid_rate":d*3,"mesh_velocity":d*4,
                "mesh_acceleration":d*5,"solid_acceleration":d*6}
        result,receipt=_prolong_fields(p,c,r,5,edges,fields)
        for k,a in fields.items():
            np.testing.assert_array_equal(result[k][:5],a)
            np.testing.assert_array_equal(result[k][7],.5*(a[0]+a[3]))
        for k in ("physical","previous_physical"):
            a=fields[k];z=result[k]
            np.testing.assert_array_equal(z[5,:7],.5*(a[0,:7]+a[1,:7]))
            np.testing.assert_array_equal(z[5,7:],0.)
            np.testing.assert_array_equal(z[6,:7],0.)
            np.testing.assert_array_equal(z[6,7:],.5*(a[0,7:]+a[2,7:]))
            self.assertEqual(receipt[k]["zeroed_nonzero_components"],10)
        for k in ("fluid_rate","mesh_velocity","mesh_acceleration"):
            np.testing.assert_array_equal(result[k][6],0.)
            np.testing.assert_array_equal(result[k][5],.5*(fields[k][0]+fields[k][1]))
        for k in ("solid_displacement","previous_displacement","solid_acceleration"):
            np.testing.assert_array_equal(result[k][5],0.)
            np.testing.assert_array_equal(result[k][6],.5*(fields[k][0]+fields[k][2]))
