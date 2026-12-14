import unittest
from importlib.util import find_spec
import numpy as np
from eonmesh.fluid_history_rank import history_rate_basis, diagnose_history
from tests import test_fluid_history_feasibility as fixtures


class HistoryRateBasisTests(unittest.TestCase):
    def test_exact_invisible_history_pair(self):
        H=np.array([[2.,-1.,0.,0.],[0.,0.,3.,-1.]])
        Q,r=history_rate_basis(H)
        self.assertEqual((r['rank'],r['invisible_directions']),(2,2))
        np.testing.assert_allclose(Q.T@Q,np.eye(2),atol=1e-14)
        np.testing.assert_allclose(H@Q@Q.T,H,atol=1e-14)
        np.testing.assert_allclose((H@Q)@(H@Q).T,H@H.T,atol=1e-14)

    def test_zero_and_invalid_map(self):
        Q,r=history_rate_basis(np.zeros((3,4)))
        self.assertEqual(Q.shape,(4,0));self.assertEqual(r['invisible_directions'],4)
        for bad in ([],[[np.nan]],np.zeros((0,2))):
            with self.assertRaises(ValueError):history_rate_basis(bad)


@unittest.skipUnless(find_spec('scipy'),'requires scipy')
class HistoryRankTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.FluidHistoryFeasibilityTests();self.f.setUp()

    def diagnose(self,q,a):
        f=self.f
        return diagnose_history(f.x,f.t,q,a,f.f,f.tags,{2:1.},f.cap,.15,.1,**f.controls)

    def test_compression_and_constant_test(self):
        q=self.f.perturbed();a,_,sol=self.f.solve(q)
        r=self.diagnose(q,a)
        self.assertEqual(r['measure_ranks'],[1,1,1])
        self.assertEqual(r['history_rate_map']['invisible_directions'],3)
        self.assertAlmostEqual(r['solution_normalized_correction_l2'],sol['iterations'][-1]['correction_l2'],places=12)
        for case in r['cases'].values():
            self.assertEqual(case['full']['rank'],case['compressed']['rank'])
            self.assertEqual(case['full']['variables']-case['compressed']['variables'],3)
            self.assertLess(case['compressed_gram_relative_error'],1e-13)
            self.assertLess(case['constant_test_left_action_relative'],1e-13)
            self.assertLess(case['lifted_step_difference_l2'],1e-12)

    def test_frozen_geometry_and_trace_rejected(self):
        q=self.f.q.copy()
        for idx in ((0,4,4),(1,0,0),(2,4,3)):
            a=q.copy();a[idx]+=1e-5
            with self.assertRaisesRegex(ValueError,'frozen fields'):self.diagnose(q,a)


if __name__=='__main__':unittest.main()
