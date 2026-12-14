import unittest
from importlib.util import find_spec
import numpy as np
from eonmesh.fluid_history_feasibility import solve_history, FluidFeasibilityError
from tests import test_fluid_history_feasibility as fixtures


@unittest.skipUnless(find_spec('scipy'),'requires scipy')
class CompressedHistoryTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.FluidHistoryFeasibilityTests();self.f.setUp()

    def test_compare_nonlinear_paths(self):
        q=self.f.perturbed();before=q.copy()
        a,r,full=self.f.solve(q)
        b,s,compressed=self.f.solve(q,compress_history=True)
        np.testing.assert_allclose(b,a,rtol=0,atol=1e-12)
        np.testing.assert_allclose(s,r,rtol=0,atol=1e-11)
        np.testing.assert_array_equal(q,before)
        self.assertEqual(full['variables']-compressed['variables'],3)
        self.assertEqual(compressed['full_variables'],full['variables'])
        self.assertEqual(compressed['history_compression']['rank'],3)
        self.assertEqual(compressed['history_compression']['invisible_directions'],3)
        self.assertEqual(full['row_family_scales'],compressed['row_family_scales'])
        self.assertEqual(full['iterations'][-1]['rank'],compressed['iterations'][-1]['rank'])
        self.assertAlmostEqual(full['lifted_correction_l2'],compressed['lifted_correction_l2'],places=12)
        self.assertLess(max(compressed['final_row_peaks']),1e-12)
        self.assertLess(max(np.ravel(compressed['integral_max_relative_error'])),1e-12)

    def test_exact_base_and_no_history_coordinates(self):
        f=self.f
        # One interior node and one independent integral leave no velocity
        # corrections. Compression must handle the zero-column rate map.
        x=f.x[:5];t=np.array([[4,1,2,3],[0,4,2,3],[0,1,4,3],[0,1,2,4]])
        q=f.q[:,:5].copy()
        a,_,r=solve_history(x,t,q,f.f,f.tags,{2:1.},f.cap,f.req,f.scale,.15,.1,
                            **f.controls,compress_history=True)
        np.testing.assert_array_equal(a,q)
        self.assertEqual(r['variables'],5)
        self.assertEqual(r['history_compression']['rank'],0)
        self.assertEqual(r['lifted_correction_l2'],0.)

    def test_rejection_controls_unchanged(self):
        q=self.f.perturbed()
        with self.assertRaises(FluidFeasibilityError):
            self.f.solve(q,compress_history=True,radius=1e-12,max_iterations=2)
        q[0,4,0]+=.01
        with self.assertRaisesRegex(ValueError,'baseline dual'):
            self.f.solve(q,compress_history=True)
        with self.assertRaises(ValueError):self.f.solve(compress_history=1)


if __name__=='__main__':unittest.main()
