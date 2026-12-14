"""CORE-06B: local prescribed fluid layer targets and per-column geometry."""
import unittest
from importlib.util import find_spec

import numpy as np

from eonmesh.layer_columns import audit_columns, reconstruct_columns
from eonmesh.layer_thickness import audit, settings, wall_targets


def field():
    return dict(thickness=dict(source="user_assumption",
                               points=[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                               values=[.1, .12, .15], max_distance=.01, neighbors=1),
                layers=2, growth=2., max_neighbor_ratio=1.5)


def fixture():
    wall = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    h = np.array([.1, .12, .15])
    middle, core = wall.copy(), wall.copy()
    middle[:, 2], core[:, 2] = h/3, h
    p = np.vstack((core, middle, wall))
    w = np.array([[0, 1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8]])
    return p, np.array([[6, 7, 8]]), w, h


class LocalLayerThicknessTests(unittest.TestCase):
    def test_column_vector_targets_and_invalid_layout(self):
        p, _, w, h = fixture()
        columns = reconstruct_columns(w, len(p), 2)
        np.testing.assert_array_equal(columns[:, 0], [6, 7, 8])
        result = audit_columns(p, w, layers=2, growth=2., thickness=h)
        self.assertLess(result["max_relative_thickness_error"], 1e-13)
        for bad in ([.1, .12], [.1, -.12, .15], [.1, np.nan, .15],
                    [[.1], [.12], [.15]], [True, True, True]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit_columns(p, w, layers=2, growth=2., thickness=bad)
        with self.assertRaisesRegex(ValueError, "thickness differs"):
            audit_columns(p, w, layers=2, growth=2., thickness=.1)

    def test_constant_and_policy_validation(self):
        p, wall, _, _ = fixture()
        nodes, h, info = wall_targets(p, wall, dict(thickness=.2), 1.)
        np.testing.assert_array_equal(nodes, [6, 7, 8])
        np.testing.assert_allclose(h, .2)
        self.assertEqual(info["max_neighbor_ratio"], 1.)
        self.assertIsNone(info["neighbor_ratio_limit"])
        for value in (True, .9, 11, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                settings(dict(thickness=.2, max_neighbor_ratio=value))
        spec = field()
        del spec["max_neighbor_ratio"]
        self.assertEqual(settings(spec)[1], 1.5)

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy for sampled thickness")
    def test_sampled_thickness_reconstruction_in_recipe_units(self):
        p, wall, w, h = fixture()
        for scale in (1., 1e-3, 1e-6):
            info = audit(p*scale, wall, w, field(), scale)
            self.assertTrue(info["prescribed_thickness_verified"])
            self.assertEqual(info["wall_nodes"], 3)
            self.assertEqual(info["wall_edges"], 3)
            self.assertAlmostEqual(info["max_neighbor_ratio"], 1.5)
            self.assertAlmostEqual(info["column_thickness"]["min_thickness"], h.min()*scale)
            self.assertAlmostEqual(info["column_thickness"]["max_thickness"], h.max()*scale)
            self.assertLess(info["column_thickness"]["max_relative_thickness_error"], 1e-12)

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy for sampled thickness")
    def test_sampled_coverage_and_neighbor_ratio_rejection(self):
        p, wall, _, _ = fixture()
        cfg = field()
        cfg["max_neighbor_ratio"] = 1.4
        with self.assertRaisesRegex(ValueError, "neighbor ratio"):
            wall_targets(p, wall, cfg, 1.)
        cfg = field()
        cfg["thickness"]["points"] = [[0., 0., 0.]]
        cfg["thickness"]["values"] = [.1]
        with self.assertRaisesRegex(ValueError, "coverage"):
            wall_targets(p, wall, cfg, 1.)

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy for sampled thickness")
    def test_valid_growth_alone_is_insufficient_and_wall_ids_must_match(self):
        p, wall, w, _ = fixture()
        forged = p.copy()
        # Stretch an entire column consistently; its growth remains valid.
        forged[[0, 3], 2] *= 1.1
        audit_columns(forged, w, layers=2, growth=2.)
        with self.assertRaisesRegex(ValueError, "thickness differs"):
            audit(forged, wall, w, field(), 1.)
        with self.assertRaisesRegex(ValueError, "wall identities"):
            audit(p, np.array([[0, 1, 2]]), w, dict(thickness=.1, layers=2, growth=2.), 1.)


if __name__ == "__main__":
    unittest.main()
