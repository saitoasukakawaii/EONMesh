"""Geometric invariants of discrete conformal charts."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("scipy"):
    from eonmesh.conformal import _simple_boundary, flatten_surface


def cylinder(n=12, m=5):
    angles = 2 * np.pi * np.arange(n) / n
    x = [[np.cos(t), np.sin(t), z] for z in range(m) for t in angles]
    f = []
    for i in range(m - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            f.extend([[a, b, a + n], [b, b + n, a + n]])
    return np.array(x), np.array(f)


@unittest.skipUnless(find_spec("scipy"), "requires eonmesh[atlas]")
class ConformalTests(unittest.TestCase):
    def check_charts(self, xyz, tri, charts, limit=2.5):
        ids = np.concatenate([c.faces for c in charts])
        np.testing.assert_array_equal(np.sort(ids), np.arange(len(tri)))
        for c in charts:
            source = c.nodes[c.triangles]
            np.testing.assert_array_equal(np.sort(source, axis=1), np.sort(tri[c.faces], axis=1))
            a, b, d = xyz[source].transpose(1, 0, 2)
            areas = np.linalg.norm(np.cross(b - a, d - a), axis=1) / 2
            p, q, r = c.uv[c.triangles].transpose(1, 0, 2)
            planar = np.linalg.det(np.stack([q - p, r - p], axis=1)) / 2
            self.assertTrue(np.all(planar > 0))
            self.assertLessEqual(c.distortion.max(), limit)
            self.assertGreaterEqual(c.distortion.min(), 1)
            np.testing.assert_allclose(areas.sum(), planar.sum(), rtol=1e-11)
            np.testing.assert_allclose(planar / areas, c.area_scale, rtol=1e-11)
            edges = np.stack([c.triangles, np.roll(c.triangles, 1, 1)], axis=2)
            keys, count = np.unique(np.sort(edges.reshape(-1, 2)), axis=0, return_counts=True)
            self.assertEqual(len(c.nodes) - len(keys) + len(c.faces), 1)
            self.assertTrue(_simple_boundary(c.uv, keys[count == 1]))

    def test_developable_cylinder_opens_one_seam_with_isometric_edges(self):
        x, f = cylinder()
        f[::3] = f[::3, ::-1]
        charts = flatten_surface(x, f)
        self.check_charts(x, f, charts)
        self.assertEqual(len(charts), 1)
        c = charts[0]
        self.assertEqual(len(c.nodes), len(x) + 5)
        np.testing.assert_allclose(c.distortion, 1, atol=1e-11, rtol=0)
        np.testing.assert_allclose(c.area_scale, 1, atol=1e-11, rtol=0)
        for coords in (x[c.nodes], c.uv):
            e = coords[c.triangles] - coords[np.roll(c.triangles, 1, axis=1)]
            lengths = np.linalg.norm(e, axis=2)
            if coords.shape[1] == 3:
                original = lengths
            else:
                np.testing.assert_allclose(original, lengths, rtol=1e-11)

    def test_multiple_boundary_loops_and_region_coverage(self):
        x, f = cylinder(n=18, m=8)
        # Two separate openings through the wall of the cylinder.
        f = np.delete(f, [2 * (18 * 2 + 3), 2 * (18 * 5 + 12)], axis=0)
        charts = flatten_surface(x, f)
        self.check_charts(x, f, charts)
        reg = np.where(x[f].mean(axis=1)[:, 2] < 4, 11, 7)
        charts = flatten_surface(x, f, reg)
        self.check_charts(x, f, charts)
        self.assertEqual({c.region for c in charts}, {7, 11})
        for c in charts:
            self.assertTrue(np.all(reg[c.faces] == c.region))

    def test_closed_surface_splits_and_retains_every_face(self):
        x = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
        f = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1]])
        charts = flatten_surface(x, f, max_k=1.01)
        self.assertGreater(len(charts), 1)
        self.check_charts(x, f, charts, 1.01)

    def test_tight_limit_splits_curved_disk(self):
        x = np.array([[0, 0, 0.3], [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
        f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
        self.assertEqual(len(flatten_surface(x, f)), 1)
        charts = flatten_surface(x, f, max_k=1.001)
        self.assertGreater(len(charts), 1)
        self.check_charts(x, f, charts, 1.001)

    def test_boundary_rejects_crossings_and_nonlocal_contacts(self):
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        for pts in ([[0, 0], [1, 1], [0, 1], [1, 0]],
                    [[0, 0], [2, 0], [1, 0], [0, 1]]):
            self.assertFalse(_simple_boundary(np.array(pts, float), edges))

    def test_reject_invalid_topology_and_geometry(self):
        x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
        for message, tri in [
            ("duplicate", [[0, 1, 2], [0, 2, 1]]),
            ("non-manifold edge", [[0, 1, 2], [0, 1, 3], [0, 1, 4]]),
            ("non-manifold vertex", [[0, 1, 2], [0, 3, 4]]),
            ("degenerate", [[0, 0, 1]]),
            ("indices", [[0, 1, 8]]),
        ]:
            with self.subTest(tri=tri), self.assertRaisesRegex(ValueError, message):
                flatten_surface(x, tri)
        for limit in (1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "max_k"):
                flatten_surface(x, [[0, 1, 2]], max_k=limit)
