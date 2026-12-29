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

    def test_equal_and_opposite_port_errors_remain_local(self):
        p = np.vstack([X, 2 * X + 4])
        t = np.vstack([T, T + len(X)])[[0, 2, 1, 3]]
        a = FaceBalance(p, t, fluid_components=2)
        np.testing.assert_array_equal(a.component, [0, 1, 0, 1])
        q = np.zeros(len(a.face))
        q[a.inner] = [2.0, -3.0]
        for i, signed in enumerate([0.05, -0.05]):
            q[np.flatnonzero((a.i == i) & (a.j < 0))[0]] = signed
        v = a.reference_volumes
        corrected, raw, drift = a.recover_components(v, v, q)
        np.testing.assert_array_equal(q[a.boundary], corrected[a.boundary])
        np.testing.assert_allclose(raw, a.net(q))
        np.testing.assert_allclose(drift, [0.05, -0.05], atol=1e-15)
        np.testing.assert_allclose(a.net(corrected), [0.025, -0.025, 0.025, -0.025])
        with self.assertRaisesRegex(ValueError, "recover_components"):
            a.recover(v, v, q)

    def test_motion_inverted_only_between_valid_endpoints(self):
        a = FaceBalance(X, T)
        y = X * [-1.5, -0.8, 1]
        with self.assertRaisesRegex(ValueError, "swept"):
            a.geometry(X, y, X * 0, 1)

    def test_independent_single_tet_channels_and_shared_node_rejection(self):
        p = np.vstack([X, X + 4])
        t = np.vstack([T[0], T[0] + len(X)])
        a = FaceBalance(p, t, fluid_components=2)
        before, after, q, _ = a.geometry(p, p, p * 0, 1)
        q[0] = 0.1
        np.testing.assert_array_equal(a.recover_components(before, after, q)[0], q)
        t[1, 0] = 0
        with self.assertRaisesRegex(ValueError, "share nodes"):
            FaceBalance(p, t, fluid_components=2)
        for count in (True, 1.0, 0, 3):
            with self.assertRaisesRegex(ValueError, "components"):
                FaceBalance(X, T, fluid_components=count)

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
