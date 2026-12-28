import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("scipy"):
    from eonmesh.ale_transport import FaceBalance, pulse_washout

X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
T = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])


@unittest.skipUnless(find_spec("scipy"), "requires eonmesh[anatomy]")
class AleTransportTests(unittest.TestCase):
    def test_linear_grid_motion_identity(self):
        a = FaceBalance(X, T)
        y = X @ np.array([[1.0, 0.1, 0.1], [0.1, 0.95, 0.12], [0.05, 0, 0.97]]) + [
            0.05,
            0.003,
            -0.02,
        ]
        v, w, q, swept = a.geometry(X, y, (y - X) / 0.07, 0.07)
        np.testing.assert_allclose(q, 0, atol=1e-16)
        np.testing.assert_allclose(a.net(swept), w - v, atol=1e-16)
        with self.assertRaisesRegex(ValueError, "inverted"):
            a.geometry(X, X[[0, 1, 2, 4, 3]], 0 * X, 0.07)

    def test_area_weighted_recovery(self):
        self.check_recovery("area_over_distance")

    def test_uniform_recovery(self):
        self.check_recovery("uniform")

    def check_recovery(self, choice):
        a = FaceBalance(X, T, weights=choice)
        v = np.array([1 / 6, 1 / 6])
        q = np.zeros(len(a.i))
        q[a.inner] = 1.0
        q[np.flatnonzero((a.i == 0) & (a.j == -1))[0]] = -0.01
        q[np.flatnonzero((a.i == 1) & (a.j == -1))[0]] = 0.01
        recovered, raw, error = a.recover(v, v, q)
        self.assertEqual(error, 0)
        self.assertEqual(np.max(abs(raw)), 0.99)
        np.testing.assert_array_equal(q[a.boundary], recovered[a.boundary])
        np.testing.assert_allclose(a.net(recovered), 0, atol=1e-16)
        positive = a.section_matrix([([0, 1, 2], 3, 0)])
        negative = a.section_matrix([([2, 0, 1], 4, 0)])
        np.testing.assert_allclose(positive @ recovered, 0.01)
        np.testing.assert_allclose(negative @ recovered, -0.01)
        flow = pulse_washout(a, [True, False], [(v, recovered)], dt=0.01, periods=100)
        self.assertFalse(flow["right_censored"])
        self.assertLess(flow["max_relative_tracer_defect"], 1.0e-13)
        self.assertAlmostEqual(
            flow["half_s"], 0.01 * np.log(2) / np.log(1 + 0.01 * 6), delta=1.0e-4
        )
        self.assertEqual(flow["peak_concentration"], 1.0)
        q[a.boundary[0]] += 0.02
        r, _, drift = a.recover(v, v, q)
        self.assertAlmostEqual(drift, 0.02)
        np.testing.assert_allclose(a.net(r), 0.01, atol=1e-15)

    def test_nonphysical_or_duplicate_sections_rejected(self):
        a = FaceBalance(X, T)
        with self.assertRaisesRegex(ValueError, "owner"):
            a.section_matrix([([0, 1, 2], 7, 0)])
        with self.assertRaisesRegex(ValueError, "repeated"):
            a.section_matrix([([0, 1, 2], 3, 0), ([0, 1, 2], 4, 1)])
        with self.assertRaisesRegex(ValueError, "connected"):
            FaceBalance(np.vstack([X, X + 4]), np.vstack([T, T + len(X)]))
