import importlib.util
import unittest

import numpy as np

from eonmesh.solid_dynamics import history_rows
from eonmesh.solid_endpoint_feasibility import SolidFeasibilityError, solve_endpoint


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy')
class SolidEndpointFeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                           [0., 0., 1.], [1., 1., 1.]])
        self.t = np.array([[0, 1, 2, 3], [4, 2, 1, 3]])
        self.free = np.array([1, 3])
        self.fixed = np.array([0, 2, 4])
        self.dt = .1
        self.d = np.tile([.01, -.02, .03], (5, 1))
        self.v = np.tile([.2, -.1, .3], (5, 1))
        self.pd = self.d-self.dt*self.v
        self.pv = self.v.copy()
        self.cfg = dict(young=100., poisson=.29, density=1.7,
                        free_nodes=self.free, displacement_scale=1.,
                        velocity_scale=1., momentum_atol=1e-11,
                        kinematic_atol=1e-12)
        self.bad_d, self.bad_v = self.d.copy(), self.v.copy()
        self.bad_d[self.free] += [[.001, -.002, .0004], [-.0005, .001, .0007]]
        self.bad_v[self.free] += [[-.002, .001, .002], [.001, -.003, .001]]

    def solve(self, d, v, **kwargs):
        cfg = dict(self.cfg, **kwargs)
        return solve_endpoint(self.X, self.t, d, v, self.pd, self.pv, self.dt, **cfg)

    def test_recover_be_and_bdf2_for_both_materials(self):
        for law in ('linear', 'neo_hookean'):
            for previous_dt in (0., .08):
                od = self.pd-previous_dt*self.v
                hist = dict(previous_dt=previous_dt, older_displacement=od,
                            older_velocity=self.v)
                original = [q.copy() for q in (self.bad_d, self.bad_v, self.pd, self.pv, od)]
                d, v, info = self.solve(self.bad_d, self.bad_v, law=law, **hist)
                np.testing.assert_allclose(d, self.d, rtol=0, atol=1e-11)
                np.testing.assert_allclose(v, self.v, rtol=0, atol=1e-10)
                np.testing.assert_array_equal(d[self.fixed], self.bad_d[self.fixed])
                np.testing.assert_array_equal(v[self.fixed], self.bad_v[self.fixed])
                for a, b in zip((self.bad_d, self.bad_v, self.pd, self.pv, od), original):
                    np.testing.assert_array_equal(a, b)
                r = history_rows(self.X, self.t, d, v, self.pd, self.pv, self.dt,
                                 young=100., poisson=.29, density=1.7, law=law, **hist)
                self.assertLessEqual(np.max(np.abs(r['residual'][self.free])), 1e-11)
                self.assertLessEqual(np.max(np.abs(r['kinematic_residual'])), 1e-12)
                self.assertLessEqual(info['correction_l2'], .02)
                self.assertEqual(info['time_order'], 2 if previous_dt else 1)
                self.assertTrue(info['fixed_trace_preserved'])
                self.assertFalse(info['native_restart_compatible'])

    def test_already_feasible_is_exact_no_op(self):
        d, v, info = self.solve(self.d, self.v)
        np.testing.assert_array_equal(d, self.d)
        np.testing.assert_array_equal(v, self.v)
        self.assertEqual(info['correction_l2'], 0.)
        self.assertEqual(len(info['iterations']), 1)
        self.assertFalse(np.shares_memory(d, self.d))
        self.assertFalse(np.shares_memory(v, self.v))

    def test_radius_rejects_incompatible_or_momentum_only_perturbation(self):
        with self.assertRaises(SolidFeasibilityError):
            self.solve(self.bad_d, self.bad_v, radius=1e-9)
        # This baseline is already kinematically consistent but not in
        # momentum equilibrium; the radius must also bound Newton updates.
        v = (self.bad_d-self.pd)/self.dt
        v[self.fixed] = self.v[self.fixed]
        with self.assertRaises(SolidFeasibilityError):
            self.solve(self.bad_d, v, radius=1e-9)

    def test_fixed_kinematic_mismatch_rejected(self):
        v = self.v.copy()
        v[self.fixed[0], 0] += .001
        with self.assertRaisesRegex(SolidFeasibilityError, 'fixed trace'):
            self.solve(self.d, v)

    def test_geometry_gate_and_invalid_controls(self):
        with self.assertRaisesRegex(SolidFeasibilityError, 'Jacobian'):
            self.solve(self.d, self.v, minimum_jacobian=1.01)
        for free in ([], [1, 1], [-1], [5], [1.5]):
            with self.assertRaises(ValueError):
                self.solve(self.d, self.v, free_nodes=free)
        with self.assertRaises(ValueError):
            self.solve(self.d, self.v, displacement_scale=0.)
        with self.assertRaises(ValueError):
            self.solve(self.d, self.v, previous_dt=.08)


if __name__ == '__main__':
    unittest.main()
