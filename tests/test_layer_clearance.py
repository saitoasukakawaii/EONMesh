"""CORE-06C: bounded geometric preflight reduction and wall-column readback."""
import unittest

import numpy as np

from eonmesh.layer_clearance import limit, settings
from eonmesh.layer_thickness import audit


def slab(heights=(1., 1., 1., 1.)):
    base = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    top = base.copy()
    top[:, 2] = heights
    p = np.vstack((base, top))
    wall = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7]])
    inward = np.vstack((np.tile([0.,0.,1.], (4,1)), np.tile([0.,0.,-1.], (4,1))))
    return p, wall, np.arange(8), inward


class ClearanceTests(unittest.TestCase):
    def test_parallel_wall_exact_cap_and_scale(self):
        p, f, n, d = slab()
        h = np.full(8, .8)
        for scale in (1., .001, 1000.):
            out, info = limit(p*scale, f, n, d, h*scale,
                              {"fraction": .4, "min_fraction": .5},
                              max_neighbor_ratio=1.5)
            np.testing.assert_allclose(out, .4*scale, rtol=1e-13)
            self.assertEqual(info["transverse_hits"], 8)
            self.assertEqual(info["directly_capped_nodes"], 8)
            self.assertEqual(info["reduced_nodes"], 8)
            self.assertAlmostEqual(info["min_retained_fraction"], .5)
            self.assertFalse(info["swept_collision_certified"])

    def test_local_cap_propagates_on_wall_edges(self):
        p, f, n, d = slab((.25, 1., 1., .25))
        out, info = limit(p, f, n, d, np.full(8, .4),
                          {"fraction": .4, "min_fraction": .2},
                          max_neighbor_ratio=1.5)
        np.testing.assert_allclose(out, [.1,.15,.15,.1,.1,.15,.15,.1], rtol=1e-12)
        self.assertEqual(info["directly_capped_nodes"], 4)
        self.assertEqual(info["reduced_nodes"], 8)
        self.assertAlmostEqual(info["max_effective_neighbor_ratio"], 1.5)

    def test_no_hit_and_failed_minimum_are_explicit(self):
        p, f, n, d = slab()
        out, info = limit(p[:4], f[:2], n[:4], d[:4], np.full(4,.2),
                          {}, max_neighbor_ratio=1.5)
        np.testing.assert_array_equal(out, np.full(4,.2))
        self.assertEqual(info["transverse_hits"], 0)
        self.assertEqual(info["reduced_nodes"], 0)
        with self.assertRaisesRegex(ValueError, "minimum thickness fraction"):
            limit(p, f, n, d, np.full(8,.8), {"fraction": .4, "min_fraction": .6},
                  max_neighbor_ratio=1.5)

    def test_per_column_replay_from_final_geometry(self):
        p, f, n, d = slab()
        h, _ = limit(p, f, n, d, np.full(8,.8),
                     {"fraction": .4, "min_fraction": .5}, max_neighbor_ratio=1.5)
        # Core -> middle -> original wall, with two equal layers.
        xyz = np.vstack((p+d*h[:,None], p+d*h[:,None]/2, p))
        wedges = np.vstack((np.column_stack((f, f+8)), np.column_stack((f+8, f+16))))
        policy = dict(thickness=.8, layers=2, growth=1.,
                      clearance_guard={"fraction": .4, "min_fraction": .5})
        result = audit(xyz*.001, f+16, wedges, policy, .001)
        self.assertTrue(result["effective_thickness_verified"])
        self.assertTrue(result["automatic_thickness_reduction"])
        self.assertFalse(result["prescribed_thickness_verified"])
        self.assertEqual(result["clearance_guard"]["reduced_nodes"], 8)
        self.assertLess(result["column_thickness"]["max_relative_thickness_error"], 1e-12)
        bad = xyz.copy()
        bad[0] = p[0]+d[0]*.39
        bad[8] = p[0]+d[0]*.39/2
        with self.assertRaisesRegex(ValueError, "thickness differs"):
            audit(bad*.001, f+16, wedges, policy, .001)

    def test_invalid_policy_or_geometry(self):
        for cfg in ({"fraction": True}, {"fraction": .6}, {"min_fraction": 0},
                    {"min_fraction": 1.1}, {"unknown": 1}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                settings(cfg)
        p, f, n, d = slab()
        with self.assertRaisesRegex(ValueError, "unit inward"):
            limit(p, f, n, d*2, np.ones(8), {}, max_neighbor_ratio=1.5)
        with self.assertRaises(ValueError):
            limit(p, f, n[::-1], d, np.ones(8), {}, max_neighbor_ratio=1.5)
        with self.assertRaises(ValueError):
            limit(p, f, n, d, np.ones(8), {}, max_neighbor_ratio=.9)


if __name__ == "__main__":
    unittest.main()
