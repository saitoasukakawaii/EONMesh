"""Regression for positive thin hulls that pass Qhull subdivision checks."""
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from eonmesh import conservative_remap as remap


def slab(d):
    x = np.vstack((np.zeros(3), np.eye(3)))
    y = np.array([[0., 0., d], [0., 1., d],
                  [1., 0., d], [0., 0., d-1]])
    # Integrate the smaller triangular slice on either side of z=d/2.
    return x, y, d/2 - 3*d*d/4 + 7*d**3/24


@unittest.skipUnless(find_spec("scipy"), "install eonmesh[dissection]")
class OverlapResolutionScreen(unittest.TestCase):
    def test_positive_thin_slab_uses_original_halfspaces(self):
        from eonmesh import exact_overlap, p1_projection
        x, y, volume = slab(2.**-36)
        # Dyadic translations and rescaling preserve the exact input geometry.
        for scale in (2.**-10, 1., 2.**10):
            with self.subTest(scale=scale):
                a, b = [(v + [2., -4., 8.])*scale for v in (x, y)]
                expected = volume*scale**3
                with patch("scipy.spatial.ConvexHull", side_effect=AssertionError("underresolved hull reached Qhull")), \
                     patch.object(exact_overlap, "intersection", wraps=exact_overlap.intersection) as exact:
                    value = remap.intersection_volume(a, b)
                    _, weights, _, _ = remap.intersection_subtetrahedra(a, b)
                    forward = p1_projection.cross_mass(a, b)
                    reverse = p1_projection.cross_mass(b, a)
                    self.assertEqual(exact.call_count, 4)
                np.testing.assert_allclose([value, weights.sum(), forward.sum(), reverse.sum()],
                                           expected, rtol=2e-12, atol=0)
                np.testing.assert_allclose(forward, reverse.T, rtol=2e-10,
                                           atol=expected*2e-13)

    def test_resolved_slab_still_uses_fast_path(self):
        from scipy.spatial import ConvexHull
        from eonmesh import exact_overlap, p1_projection
        x, y, expected = slab(2.**-12)
        with patch.object(exact_overlap, "intersection", side_effect=AssertionError("unnecessary exact path")), \
             patch("scipy.spatial.ConvexHull", wraps=ConvexHull) as hull:
            value = remap.intersection_volume(x, y)
            block = p1_projection.cross_mass(x, y)
            self.assertEqual(hull.call_count, 2)
        np.testing.assert_allclose([value, block.sum()], expected, rtol=2e-9, atol=0)


if __name__ == "__main__":
    unittest.main()
