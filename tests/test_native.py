"""Cross-check the optional wheel against independent Python implementations."""
from importlib.util import find_spec
import unittest
import numpy as np
from eonmesh.quality import analyze
from eonmesh import native
from tests.benchmark_large_mesh import grid


@unittest.skipUnless(find_spec("_eonmesh"), "native wheel optional")
class NativeTests(unittest.TestCase):
    def test_mesh(self):
        p, t = grid(8)
        r = np.where(np.arange(len(t)) % 3, 20, 10)
        a = analyze(p, t, r)
        b = analyze(p, t, r, backend="native")
        for key in ("faces", "owners", "neighbors"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        for key in ("volumes", "mean_ratio"):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), rtol=2e-14)
        off, ids, adj = native.topology(p, t, r)
        for i in range(len(p)):
            np.testing.assert_array_equal(ids[off[i]:off[i+1]], np.where(t == i)[0])
        for i, j in zip(*np.where(adj >= 0)):
            k = adj[i, j]
            self.assertIn(i, adj[k])
            self.assertEqual(set(t[i]) & set(t[k]), set(np.delete(t[i], j)))

    def test_invalid(self):
        p, t = grid(2)
        r = np.ones(len(t), int)
        for args in [(p, t.astype(float), r), (p, t[:, ::-1][:, [1, 0, 2, 3]], r),
                     (p, t - 1, r), (p, t, -r), (p, t, r[:-1]), (p * np.nan, t, r),
                     (p, np.vstack([t, t[0]]), np.r_[r, 1]), (np.vstack([p, [3]*3]), t, r)]:
            with self.assertRaises(ValueError):
                analyze(*args, backend="native")
        with self.assertRaises(ValueError):
            analyze(p, t, r, backend="native", min_mean_ratio=1)

    def test_projection(self):
        from eonmesh.surface_projection import TriangleProjector, sampled_error
        from tests.wall_case import reference_cylinder
        p, f = reference_cylinder()
        a = TriangleProjector(p, f)
        b = TriangleProjector(p, f, backend="native")
        queries = np.random.default_rng(73).normal(size=(160, 3))
        np.testing.assert_allclose(b._native.project(queries), [a(x) for x in queries], atol=2e-14)
        self.assertLess(sampled_error(p, f, b)["max_m"], 2e-14)
        xy = np.array([[0,0,0], [1,0,0], [0,1,0]])
        p = np.vstack([xy+[0,0,z] for z in [1, -1, *range(2, 35)]])
        proj = TriangleProjector(p, np.arange(len(p)).reshape(-1, 3), backend="native")
        np.testing.assert_allclose(proj([.1, .2, 0]), [.1, .2, 1])
        with self.assertRaises(ValueError):
            proj([0, 0, np.inf])

    def test_exact(self):
        c = native.core()
        a, b, d, e = np.vstack([np.zeros(3), np.eye(3)])
        self.assertEqual(c.orient3d(a, b, d, e), 1)
        self.assertEqual(c.orient3d(a, d, b, e), -1)
        self.assertEqual(c.orient3d(a, b, d, [1, 1, 0]), 0)
        self.assertEqual(c.orient3d(a, b*1e-180, d*1e-180, e*1e-180), 1)
        self.assertEqual(c.insphere(a, b, d, e, [.5]*3), 1)
        self.assertEqual(c.insphere(a, d, b, e, [.5]*3), 1)
        self.assertEqual(c.insphere(a, b, d, e, [1]*3), 0)
        self.assertEqual(c.insphere(a, b, d, e, [1, 1, np.nextafter(1., 2.)]), -1)
        with self.assertRaises(ValueError):
            c.insphere(a, b, d, a, e)

    def test_contacts(self):
        c = native.core()
        t = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]])
        u = np.array([[.2,.2,-1], [.2,.2,1], [.5,.5,0.]])
        self.assertTrue(c.intersects(t, u))
        self.assertTrue(c.intersects(t, t+[1,0,0]))
        self.assertFalse(c.intersects(t, t+[.6,.6,0]))
        self.assertFalse(c.intersects(t, t+[0,0,1e-300]))
        s = c.Surface(np.vstack([t, u, t+3]), np.arange(9).reshape(3, 3))
        np.testing.assert_array_equal(s.collisions(), [[0, 1]])
        with self.assertRaises(ValueError):
            s.collisions(0)
