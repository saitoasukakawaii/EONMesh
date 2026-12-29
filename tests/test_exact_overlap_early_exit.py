"""Analytic coverage of ambiguous early exits in Tet4 overlap."""
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from eonmesh import conservative_remap as remap


@unittest.skipUnless(find_spec("scipy"), "install eonmesh[dissection]")
class ExactEarlyExit(unittest.TestCase):
    def setUp(self):
        self.x = np.vstack((np.zeros(3), np.eye(3)))

    def check_positive(self, y, expected):
        from eonmesh import exact_overlap, p1_projection as p1

        with patch.object(exact_overlap, "intersection",
                          wraps=exact_overlap.intersection) as fallback:
            v = remap.intersection_volume(self.x, y)
            _, w, _, _ = remap.intersection_subtetrahedra(self.x, y)
            block = p1.cross_mass(self.x, y)
            reverse = p1.cross_mass(y, self.x)
            self.assertEqual(fallback.call_count, 4)
        self.assertTrue(np.all(w > 0))
        np.testing.assert_allclose([v, w.sum(), block.sum()], expected,
                                   rtol=2e-12, atol=0)
        np.testing.assert_allclose(block, reverse.T, rtol=2e-10,
                                   atol=expected*2e-13)

    def test_cap_below_candidate_deduplication(self):
        d = 2.**-43
        self.check_positive(self.x + [1-d, 0, 0], d**3/6)

    def test_slab_below_numerical_rank_threshold(self):
        d = 2.**-48
        y = np.array([[0., 0., d], [0., 1., d],
                      [1., 0., d], [0., 0., d-1]])
        # The slice area is (1-d+z)^2/2 for 0 <= z <= d/2,
        # then (1-z)^2/2 up to d. Use the expanded integral.
        self.check_positive(y, d/2 - 3*d*d/4 + 7*d**3/24)

    def test_touch_and_separation_with_overlapping_aabbs(self):
        from eonmesh import exact_overlap, p1_projection as p1

        touching = np.vstack((self.x[1:], np.ones(3)))
        for y in (touching, touching + .125):
            with self.subTest(y=y):
                self.assertTrue(np.all(np.minimum(self.x.max(0), y.max(0))
                                       > np.maximum(self.x.min(0), y.min(0))))
                with patch.object(exact_overlap, "_cut_edges", wraps=exact_overlap._cut_edges) as cuts, \
                        patch.object(exact_overlap, "_pieces",
                                  side_effect=AssertionError("face certificate missed")):
                    self.assertIsNone(exact_overlap.intersection(
                        self.x, y, np.zeros(3), 2.))
                    self.assertEqual(cuts.call_count, 1)
                    self.assertEqual(remap.intersection_volume(self.x, y), 0.)
                    self.assertEqual(remap.intersection_volume(y, self.x), 0.)
                    self.assertEqual(len(remap.intersection_subtetrahedra(self.x, y)[1]), 0)
                    np.testing.assert_array_equal(p1.cross_mass(self.x, y),
                                                  np.zeros((4, 4)))

    def test_identical_cells_remain_fast(self):
        from eonmesh import exact_overlap, p1_projection as p1

        with patch.object(exact_overlap, "intersection",
                          side_effect=AssertionError("unnecessary exact path")):
            np.testing.assert_allclose(p1.cross_mass(self.x, self.x),
                                       (np.ones((4, 4))+np.eye(4))/120,
                                       rtol=1e-13)
