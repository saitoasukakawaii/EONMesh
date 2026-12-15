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
