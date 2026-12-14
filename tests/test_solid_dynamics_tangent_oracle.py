import importlib.util
import unittest

import numpy as np

from tests.solid_dynamics_tangent_oracle import audit_endpoint, complex_step_rows


class ArchivedTangentOracleTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                           [0., 0., 1.], [1., 1., 1.]])
        self.t = np.array([[0, 1, 2, 3], [4, 2, 1, 3]])
        self.z = np.zeros_like(self.X)
        self.cfg = dict(young=100., poisson=.29, density=1.7)

    def test_oracle_constant_translation_and_inertia(self):
        X, t = self.X[:4], self.t[:1]
        z = self.z[:4]
        dd, dv = np.ones_like(z)*.3, np.ones_like(z)*.7
        dt, previous_dt = .2, .15
        alpha = 1/dt+1/(dt+previous_dt)
        out = complex_step_rows(X, t, z, z, z, z, dt, od=z, ov=z,
                                previous_dt=previous_dt, dd=dd, dv=dv, **self.cfg)
        # Uniform directions do not change internal forces; each vertex
        # receives rho V/4 times the uniform acceleration.
        np.testing.assert_allclose(out['internal'], 0., atol=1e-13)
        np.testing.assert_allclose(out['inertia'], 1.7/24*alpha*dv, atol=1e-14)
        np.testing.assert_allclose(out['kinematic_residual'], alpha*dd-dv, atol=1e-14)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy')
    def test_full_audit_be_and_variable_bdf2(self):
        rng = np.random.default_rng(73)
        d, v = (rng.normal(size=self.X.shape)*.03 for _ in range(2))
        d[0] = v[0] = 0.
        for previous_dt in (0., .15):
            r = audit_endpoint(self.X, self.t, d, v, self.z, self.z, .2,
                               od=self.z, ov=self.z, previous_dt=previous_dt,
                               caps=np.array([0]), **self.cfg)
            self.assertEqual(set(r['directions']), {'displacement', 'velocity', 'mixed'})
            self.assertTrue(r['fixed_cap_directions_zero'])
            self.assertGreater(r['stiffness_nnz'], 0)
            self.assertGreater(r['mass_nnz'], 0)
            for direction in r['directions'].values():
                for errors in direction.values():
                    self.assertLessEqual(max(errors.values()), r['relative_limit'])


if __name__ == '__main__':
    unittest.main()
