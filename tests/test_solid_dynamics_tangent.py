import importlib.util
import unittest

import numpy as np

from eonmesh.solid_dynamics import history_rows, solid_rows
from eonmesh.solid_dynamics_tangent import history_action, solid_action, solid_blocks


class SolidTangentTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                           [0., 0., 1.], [1., 1., 1.]])
        self.t = np.array([[0, 1, 2, 3], [4, 2, 1, 3]])
        self.cfg = dict(young=100., poisson=.29, density=1.7)
        rng = np.random.default_rng(812)
        self.d, self.v, self.a = (rng.normal(size=self.x.shape)*.06 for _ in range(3))
        self.dd, self.dv, self.da = (rng.normal(size=self.x.shape) for _ in range(3))
        self.z = np.zeros_like(self.x)

    def test_partial_direction_against_centered_difference(self):
        h = 1e-6
        for law in ('linear', 'neo_hookean'):
            for d in (self.z, self.d, .6*self.x+self.d):
                cfg = dict(self.cfg, law=law)
                out = solid_action(self.x, self.t, d, d_displacement=self.dd,
                                   d_acceleration=self.da, **cfg)
                p, m = (solid_rows(self.x, self.t, d+s*h*self.dd, self.v,
                                   self.a+s*h*self.da, **cfg) for s in (1, -1))
                for k in ('internal', 'inertia', 'residual'):
                    np.testing.assert_allclose(out[k], (p[k]-m[k])/(2*h),
                                               rtol=2e-8, atol=1e-7)

    def test_translation_and_conservation(self):
        out = solid_action(self.x, self.t, self.d, d_displacement=np.ones_like(self.x),
                           **self.cfg)
        np.testing.assert_array_equal(out['residual'], 0.)
        out = solid_action(self.x, self.t, self.d, d_displacement=self.dd, **self.cfg)
        np.testing.assert_allclose(out['internal'].sum(0), 0., atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy')
    def test_sparse_blocks_and_symmetry(self):
        for law in ('linear', 'neo_hookean'):
            cfg = dict(self.cfg, law=law)
            blocks = solid_blocks(self.x, self.t, self.d, **cfg)
            K, M = blocks['displacement'], blocks['acceleration']
            out = solid_action(self.x, self.t, self.d, d_displacement=self.dd,
                               d_acceleration=self.da, **cfg)
            np.testing.assert_allclose(K@self.dd.ravel(), out['internal'].ravel(), atol=1e-12)
            np.testing.assert_allclose(M@self.da.ravel(), out['inertia'].ravel(), atol=1e-14)
            for mat in (K, M):
                self.assertEqual(mat.format, 'csr')
                np.testing.assert_allclose((mat-mat.T).toarray(), 0., atol=1e-12)
            np.testing.assert_array_equal(K[0:3, 12:15].toarray(), 0.)
            self.assertGreater(np.linalg.eigvalsh(M.toarray()).min(), 0.)

    def test_history_endpoint_chain(self):
        h = 1e-6
        for previous_dt in (0., .15):
            cfg = dict(self.cfg, previous_dt=previous_dt, older_displacement=-self.d,
                       older_velocity=-self.v)
            out = history_action(self.x, self.t, self.d, self.v, self.z, self.z, .2,
                                 d_displacement=self.dd, d_velocity=self.dv, **cfg)
            p, m = (history_rows(self.x, self.t, self.d+s*h*self.dd, self.v+s*h*self.dv,
                                 self.z, self.z, .2, **cfg) for s in (1, -1))
            for k in ('residual', 'kinematic_residual', 'acceleration', 'displacement_rate'):
                np.testing.assert_allclose(out[k], (p[k]-m[k])/(2*h), atol=1e-7, rtol=2e-8)
            alpha = 5. if previous_dt == 0. else (1+2*.2/.15)/(.2*(1+.2/.15))
            np.testing.assert_allclose(out['kinematic_residual'], alpha*self.dd-self.dv)
            self.assertEqual(out['time_order'], 1 if previous_dt == 0. else 2)

    def test_invalid_inputs(self):
        for d in (np.zeros(3), np.full(self.x.shape, np.nan)):
            with self.assertRaises(ValueError):
                solid_action(self.x, self.t, self.d, d_displacement=d, **self.cfg)
        with self.assertRaises(ValueError):
            solid_action(self.x, self.t, -2*self.x, **self.cfg)
        with self.assertRaises(ValueError):
            history_action(self.x, self.t, self.d, self.v, self.z, self.z, .2,
                           previous_dt=.1, **self.cfg)


if __name__ == '__main__':
    unittest.main()
