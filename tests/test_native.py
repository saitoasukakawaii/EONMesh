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

    def same(self, old, new):
        self.assertEqual(old.keys(), new.keys())
        for k in old:
            np.testing.assert_array_equal(old[k], new[k])

    def test_collapse(self):
        from tests.test_edge_contraction import fixture
        from eonmesh.edge_contraction import contract_edge
        p, t, r, _ = fixture()
        tags = np.arange(1, 5)
        ref = contract_edge(p, t, r, (4, 5), tags=tags)
        e = native.editor(p, t, r, tags=tags)
        before = e.snapshot()
        for u, v in ((4, 0), (4, 4), (4, -1), (6, 4)):
            with self.assertRaises(ValueError):
                e.collapse(u, v)
        with self.assertRaises(ValueError):
            e.collapse(4, 5, floor=.99)
        self.same(before, e.snapshot())
        e.collapse(4, 5)
        out = e.snapshot()
        for key in ("points", "regions", "point_ids", "tags"):
            np.testing.assert_array_equal(out[key], getattr(ref, key))
        self.assertEqual(sorted(map(tuple, out["cells"])), sorted(map(tuple, ref.cells)))
        e.undo()
        self.same(before, e.snapshot())
        for kw in (dict(protected_nodes=[5]), dict(max_star=3)):
            with self.assertRaises(ValueError):
                native.editor(p, t, r, **kw).collapse(4, 5)

    def test_split_and_rollback(self):
        p, t = grid(4)
        r = np.full(len(t), 10)
        # Freeze the right half of the cube as solid.
        r[p[t, 0].mean(axis=1) > .5] = 20
        a = analyze(p, t, r)
        labels = np.arange(len(a.faces)) + 100
        e = native.editor(p, t, r, tags=labels)
        original = e.snapshot()
        with self.assertRaises(ValueError):
            e.split(0, 1)
        with self.assertRaises(ValueError):
            e.split(50, 56)
        with self.assertRaises(ValueError):
            e.split(0, 31, floor=1)
        self.same(original, e.snapshot())
        mid = e.split(0, 31)
        self.assertEqual(mid, len(p))
        first = e.snapshot()
        e.split(mid, 31)
        self.assertEqual(e.depth, 2)
        out = e.snapshot()
        b = analyze(out["points"], out["cells"], out["regions"])
        np.testing.assert_array_equal(a.faces, b.faces)
        np.testing.assert_array_equal(labels, out["tags"])
        self.assertEqual(len(out["cells"]), len(t)+12)
        for tag in ("10", "20"):
            self.assertAlmostEqual(b.report["regions"][tag]["volume"]["sum"], .5)
        e.undo()
        self.same(first, e.snapshot())
        e.undo()
        self.same(original, e.snapshot())
        with self.assertRaises(ValueError):
            e.undo()

    def test_flips(self):
        from eonmesh.cavity import oriented
        from eonmesh.cavity44 import verify_swap
        p = np.array([[0.,0,0], [1.,0,0], [.5,.866,0], [.24046318,.19629248,.40305419],
                      [.66428016,.270842,-.05577399]])
        t = np.array([[0,1,2,3], [0,2,1,4]])
        with self.assertRaises(ValueError):
            native.editor(p, t, [10,20]).flip23([0,1,2])
        e = native.editor(p, t, [10,10])
        old = e.snapshot()
        e.flip23([0,1,2])
        q = e.snapshot()
        self.assertEqual(len(q["cells"]), 3)
        with self.assertRaises(ValueError):
            e.flip32(3, 4)
        self.same(q, e.snapshot())
        e.flip32(3, 4, improve=False)
        self.assertEqual(len(e.snapshot()["cells"]), 2)
        e.undo()
        e.undo()
        self.same(old, e.snapshot())
        p = np.array([[0.,0,-3], [0.,0,3], [-1.,0,0], [0.,-2,0], [1.,0,0], [0.,2,0]])
        t = oriented(p, [[0,1,2,3], [0,1,3,4], [0,1,4,5], [0,1,5,2]])
        e = native.editor(p, t, [10]*4)
        with self.assertRaises(ValueError):
            e.flip44(0, 1, 2, 3)
        e.flip44(0, 1, 2, 4)
        self.assertEqual(verify_swap(p, t, e.snapshot()["cells"]), ((0,1), (2,4)))
