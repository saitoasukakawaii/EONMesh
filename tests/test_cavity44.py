"""Geometry-only regression tests for strict convex 4-to-4 flips."""
import copy
import unittest

import numpy as np

from eonmesh.cavity import improve, oriented, settings
from eonmesh.cavity44 import alternatives, edge_ring, verify_swap
from eonmesh.quality import analyze
from eonmesh.transform import _replay


class OctahedralFlipTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0., 0., -3.], [0., 0., 3.],
                           [-1., 0., 0.], [0., -2., 0.],
                           [1., 0., 0.], [0., 2., 0.]])
        self.t = oriented(self.p, [[0, 1, 2, 3], [0, 1, 3, 4],
                                   [0, 1, 4, 5], [0, 1, 5, 2]])
        self.r = np.full(4, 10)
        self.cfg = settings(dict(target=.95, min_quality=.01, enable_44=True))

    def test_two_alternate_axes_and_deterministic_search(self):
        self.assertEqual(edge_ring(self.t), ((0, 1), (2, 3, 4, 5)))
        self.assertEqual([edge for edge, _ in alternatives(self.p, self.t)], [(2, 4), (3, 5)])
        before = analyze(self.p, self.t, self.r)
        p0, t0, r0 = (a.copy() for a in (self.p, self.t, self.r))
        q, s, h = improve(self.p, self.t, self.r, self.cfg)
        self.assertEqual([step["kind"] for step in h], ["4-4"])
        self.assertEqual(verify_swap(self.p, self.t, q), ((0, 1), (2, 4)))
        self.assertEqual(len(q), len(self.t))
        after = analyze(self.p, q, s)
        self.assertGreater(after.mean_ratio.min(), .84)
        self.assertGreater(after.mean_ratio.min()-before.mean_ratio.min(), .38)
        self.assertAlmostEqual(after.volumes.sum(), before.volumes.sum(), places=12)
        def boundary(a):
            f = a.faces
            return sorted(map(tuple, np.take_along_axis(
                f, (f.argmin(axis=1)[:, None]+np.arange(3))%3, axis=1).tolist()))
        self.assertEqual(boundary(before), boundary(after))
        for x, y in zip((self.p, self.t, self.r), (p0, t0, r0)):
            np.testing.assert_array_equal(x, y)
        q2, s2, h2 = improve(self.p, self.t, self.r, self.cfg)
        np.testing.assert_array_equal(q, q2)
        np.testing.assert_array_equal(s, s2)
        self.assertEqual(h, h2)

    def test_default_and_material_interface_are_unchanged(self):
        q, s, h = improve(self.p, self.t, self.r, dict(target=.95))
        self.assertEqual(h, [])
        np.testing.assert_array_equal(q, self.t)
        r = np.array([10, 10, 20, 20])
        q, s, h = improve(self.p, self.t, r, self.cfg)
        self.assertEqual(h, [])
        np.testing.assert_array_equal(q, self.t)
        np.testing.assert_array_equal(s, r)
        with self.assertRaisesRegex(ValueError, "boolean"):
            settings(dict(enable_44=1))

    def test_concave_ring_and_invalid_ring_rejected(self):
        p = self.p.copy()
        p[4] = [.15, .05, 0.]
        p[5] = [2., 2., 0.]
        t = oriented(p, self.t)
        analyze(p, t, self.r)
        self.assertEqual(alternatives(p, t), [])
        bad = self.t.copy()
        bad[0] = bad[1]
        self.assertIsNone(edge_ring(bad))
        self.assertEqual(alternatives(self.p, bad), [])
        with self.assertRaises(ValueError):
            verify_swap(self.p, self.t, bad)

    def test_replay_rejects_forged_quality_and_disabled_operation(self):
        q, s, h = improve(self.p, self.t, self.r, self.cfg)
        old = (self.p, self.t, self.r, None, None, None)
        _replay(old, self.p, q, s, "flips", h, self.cfg, [])
        forged = copy.deepcopy(h)
        forged[0]["min_gain"] *= .5
        with self.assertRaisesRegex(ValueError, "quality gain"):
            _replay(old, self.p, q, s, "flips", forged, self.cfg, [])
        with self.assertRaisesRegex(ValueError, "not enabled"):
            _replay(old, self.p, q, s, "flips", h, settings({}), [])

    def test_replay_rejects_diagonal_and_old_star_conflicts(self):
        q, s, h = improve(self.p, self.t, self.r, self.cfg)
        # Replay's incidence check is deliberately exercised with conflicting
        # input connectivity independently of the full-mesh geometry gate.
        for edge, message in (((2, 4), "preexisting simplex"),
                              ((0, 1), "edge star")):
            p = np.vstack((self.p, [[3., 4., 5.], [4., 5., 7.]]))
            extra = [*edge, 6, 7]
            t = np.vstack((self.t, extra))
            r = np.r_[self.r, 20]
            with self.assertRaisesRegex(ValueError, message):
                _replay((p, t, r, None, None, None), p,
                        np.vstack((q, extra)), np.r_[s, 20],
                        "flips", h, self.cfg, [])


if __name__ == "__main__":
    unittest.main()
