"""Independent geometric regressions for CORE-02 through CORE-04."""
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.interior_coarsen import coarsen
from eonmesh.metric_gradation import MetricGradationError, edge_log_jumps, smooth
from eonmesh.quality import analyze
from eonmesh.repair import relocate, verify_geometry
from eonmesh.tet_angles import angle_margin, dihedral_angles


def star():
    p = np.array([[0., 0., 0.], [1., 0., 0.], [.5, np.sqrt(3)/2, 0.],
                  [.5, np.sqrt(3)/6, np.sqrt(2/3)], [.46, .17, .03]])
    t = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
    return p, t, np.full(4, 10)


class AngleQualityTests(unittest.TestCase):
    def test_regular_tetra_and_scale_invariance(self):
        p, _, _ = star()
        t = np.array([[0, 1, 2, 3]])
        expected = np.degrees(np.arccos(1/3))
        for scale in (1e-120, 1., 1e120):
            np.testing.assert_allclose(dihedral_angles(p[:4]*scale, t), expected,
                                       rtol=0., atol=1e-12)
        with self.assertRaises(ValueError):
            dihedral_angles(p[:4], t[:, [1, 0, 2, 3]])

    def test_near_sliver_angles_and_chunk_identity(self):
        p = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.3, .4, 1e-8]])
        t = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
        a = dihedral_angles(p, t)
        self.assertGreater(a.min(), 0.)
        self.assertLess(a.min(), 1e-5)
        self.assertGreater(a.max(), 179.99999)
        with patch("eonmesh.tet_angles._BLOCK", 1):
            np.testing.assert_array_equal(dihedral_angles(p, t), a)

    def test_angle_target_relocation_improves_distorted_star(self):
        p, t, r = star()
        before = angle_margin(p, t).min()
        # A very low ratio target ensures angular marking is the active trigger.
        cfg = dict(target=.001, angle_target_deg=30., passes=3)
        q, _, info = relocate(p, t, r, None, cfg)
        self.assertGreater(info["accepted_moves"], 0)
        self.assertGreater(angle_margin(q, t).min(), before)
        np.testing.assert_array_equal(q[:4], p[:4])
        verify_geometry(p, q, t, r, None, cfg)
        with self.assertRaises(ValueError):
            relocate(p, t, r, None, dict(angle_target_deg=80.))

    def test_region_interface_remains_locked_even_with_anatomy(self):
        p, t, _ = star()
        region = np.array([10, 20, 20, 20])
        anatomy = np.ones(4, dtype=int)
        q, _, info = relocate(p, t, region, anatomy, dict(angle_target_deg=30.))
        np.testing.assert_array_equal(q, p)
        self.assertEqual(info["accepted_moves"], 0)


class InteriorCoarseningTests(unittest.TestCase):
    def test_restore_simplex_and_lineage(self):
        p, t, r = star()
        before = analyze(p, t, r)
        result = coarsen(p, t, r)
        self.assertEqual(result.report["accepted"], 1)
        self.assertEqual(result.report["removed_points"], [4])
        np.testing.assert_array_equal(result.points, p[:4])
        np.testing.assert_array_equal(result.point_ids, np.arange(4))
        np.testing.assert_array_equal(result.cell_map, np.zeros(4, dtype=int))
        self.assertEqual(len(result.cells), 1)
        after = analyze(result.points, result.cells, result.regions)
        self.assertAlmostEqual(after.mean_ratio.min(), 1., places=12)
        self.assertAlmostEqual(after.volumes.sum(), before.volumes.sum(), places=12)
        np.testing.assert_array_equal(p[4], [.46, .17, .03])

    def test_protected_and_mixed_regions_noop(self):
        p, t, r = star()
        for result in (coarsen(p, t, r, protected_nodes=[4]),
                       coarsen(p, t, [10, 10, 10, 20]),
                       coarsen(p, t, r, nodes=[0])):
            self.assertEqual(result.report["accepted"], 0)
            np.testing.assert_array_equal(result.points, p)
            np.testing.assert_array_equal(result.cells, t)
            np.testing.assert_array_equal(result.cell_map, np.arange(4))
        with self.assertRaises(ValueError):
            coarsen(p, t, r, nodes=[4, 4])

    def test_two_disjoint_stars_and_budget(self):
        p, t, r = star()
        x = np.vstack((p, p+[3., 0., 0.]))
        c = np.vstack((t, t+5))
        result = coarsen(x, c, np.r_[r, r], max_operations=1)
        self.assertEqual(result.report["accepted"], 1)
        self.assertEqual(len(result.cells), 5)
        self.assertEqual(len(result.points), 9)
        for parent in result.cell_map:
            self.assertTrue(0 <= parent < 5)
        # One connected component is left untouched; neither exterior changes.
        self.assertTrue(result.report["boundary_preserved"])


class MetricGradationTests(unittest.TestCase):
    def test_fixed_anchor_and_anisotropic_jump(self):
        m = np.array([np.eye(3), np.diag([4., 1., 2.]), np.eye(3)])
        original = m.copy()
        e = np.array([[0, 1], [1, 2]])
        q, report = smooth(m, e, factor=1.3, fixed_nodes=[0, 2], max_log_change=3.)
        np.testing.assert_array_equal(q[[0, 2]], m[[0, 2]])
        np.testing.assert_array_equal(m, original)
        self.assertGreater(np.linalg.eigvalsh(q).min(), 0.)
        self.assertGreater(report["initial_max_jump"], report["final_max_jump"])
        self.assertLessEqual(edge_log_jumps(q, e)[1].max(), 2*np.log(1.3)+1e-10)
        q2, report2 = smooth(m, e[::-1, ::-1], factor=1.3,
                             fixed_nodes=[2, 0], max_log_change=3.)
        np.testing.assert_array_equal(q2, q)
        self.assertEqual(report2, report)

    def test_rotated_spd_and_isolated_node(self):
        a = np.diag([4., 1., 2.])
        v = np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
        b = v@a@v.T
        m = np.array([a, (b+b.T)*.5, np.eye(3)*7])
        q, info = smooth(m, [[0, 1]], factor=1.2)
        self.assertLessEqual(info["final_max_jump"], info["jump_limit"]+1e-10)
        np.testing.assert_array_equal(q[2], m[2])

    def test_infeasible_anchors_and_change_budget(self):
        m = np.array([np.eye(3), np.eye(3)*4])
        e = [[0, 1]]
        with self.assertRaisesRegex(MetricGradationError, "fixed metric edge"):
            smooth(m, e, fixed_nodes=[0, 1])
        with self.assertRaisesRegex(MetricGradationError, "log-change budget"):
            smooth(m, e, max_log_change=.01)
        with self.assertRaises(ValueError):
            smooth(m, [[0, 0]])
        bad = m.copy()
        bad[0, 0, 0] = -1.
        with self.assertRaises(ValueError):
            smooth(bad, e)


if __name__ == "__main__":
    unittest.main()
