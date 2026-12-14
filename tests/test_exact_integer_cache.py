"""Regression of exact cached cell geometry and integer triple feasibility."""
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh import exact_overlap as exact


def run(a, b):
    origin = np.minimum(a.min(0), b.min(0))
    scale = float((np.maximum(a.max(0), b.max(0))-origin).max())
    return exact.intersection(a, b, origin, scale)


class ExactIntegerCache(unittest.TestCase):
    def setUp(self):
        exact._prepare_tet.cache_clear()
        self.x = np.vstack((np.zeros(3), np.eye(3)))

    def tearDown(self):
        exact._prepare_tet.cache_clear()

    def test_cache_reuses_geometry_not_cell_identity(self):
        x = self.x
        y = x + [.25, 0., 0.]
        result = run(x, y)
        self.assertEqual(exact._prepare_tet.cache_info().misses, 2)
        hit = run(x.copy(), y.copy())
        self.assertEqual(exact._prepare_tet.cache_info().hits, 2)
        for a, b in zip(result, hit):
            np.testing.assert_array_equal(a, b)
        y += [.25, 0., 0.]
        np.testing.assert_allclose(run(x, y)[-1], .5**3/6, rtol=1e-14)
        self.assertEqual(exact._prepare_tet.cache_info().misses, 3)
        self.assertEqual(exact._prepare_tet.cache_info().maxsize, 512)
        for k in range(520):
            exact._prepared(x + [k+2., 0., 0.])
        self.assertEqual(exact._prepare_tet.cache_info().currsize, 512)
        # Eviction cannot change computed geometry.
        np.testing.assert_array_equal(run(x, x+[.25,0.,0.])[-1], result[-1])

    def test_mixed_dyadic_lattices_and_tiny_cap(self):
        d = 2.**-43
        x = self.x
        y = x + [1-d, 0., 0.]
        for scale in (2.**-100, 1., 2.**100):
            a, b = (scale*(z+[2.,-4.,8.]) for z in (x,y))
            result, rev = run(a,b), run(b,a)
            self.assertIsNotNone(result)
            expected = (d*scale)**3/6
            np.testing.assert_allclose([result[-1], result[2].sum(), rev[-1]],
                                       expected, rtol=1e-13, atol=0)
            np.testing.assert_array_equal(result[0], rev[0])

    def test_fraction_free_separation_and_partial_overlap(self):
        x = self.x
        y = x + [.25,0.,0.]
        # Analytic partial overlap with several infeasible plane triples.
        # Geometry remains exact; all returned vertices are in both cells.
        g = run(x,y)
        np.testing.assert_allclose(g[-1], .75**3/6, rtol=1e-14)
        v = g[0]*1.25
        self.assertTrue(np.all(v>=0))
        self.assertTrue(np.all(v[:,0]>=.25))
        self.assertTrue(np.all(v.sum(axis=1)<=1+2e-15))
        # No Fraction construction on an exact face-separated pair.
        touching=np.vstack((x[1:],np.ones(3)))
        with patch.object(exact,"Fraction",side_effect=AssertionError("separated pair used Fraction")):
            self.assertIsNone(run(x,touching))

if __name__ == "__main__":
    unittest.main()
