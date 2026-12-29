"""Analytic distances and geometric counterexamples for wall fidelity checks."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from eonmesh import surface_distance
from eonmesh.surface_distance import directed, settings
from eonmesh.surface_remesh import Reference


def grid(u, v, hole=False):
    p = [[x, y, 0] for x in u for y in v]
    faces = []
    for i in range(len(u) - 1):
        for j in range(len(v) - 1):
            if hole and i == j == 1:
                continue
            a = i * len(v) + j
            b = a + len(v)
            faces.extend([[a, b, b + 1], [a, b + 1, a + 1]])
    return Reference(p, faces)


class SurfaceDistanceTests(unittest.TestCase):
    def test_controls(self):
        for bad in (
            None,
            {"depth": 2},
            {"max_depth": True},
            {"max_depth": 37},
            {"max_patches": 0},
            {"max_patches": 3.0},
            {"max_uncertainty": -1},
            {"max_uncertainty": float("inf")},
            {"max_uncertainty": False},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                settings(bad)

    def test_partition_covers_whole_parent(self):
        rng = np.random.default_rng(4921)
        x = rng.random((256, 3, 3))
        y = rng.random(x.shape)
        _, b = surface_distance._to_triangle(x, y)
        # Include a cut through a vertex and a facet with no projected cuts.
        b[0] = [[1, 1, 1], [0, 1, 1], [-1, 1, 1]]
        b[1] = np.ones((3, 3))

        def areas(q):
            return np.cross(q[..., 1, :] - q[..., 0, :], q[..., 2, :] - q[..., 0, :])

        for depth in (0, 3):
            seen = []
            cuts = surface_distance._plan(b, depth, np.arange(len(x)))
            for rows, sub in surface_distance._partition(x, *cuts):
                seen.extend(rows)
                area = areas(sub)
                np.testing.assert_allclose(area.sum(axis=1), areas(x[rows]), rtol=1e-12, atol=1e-14)
                self.assertTrue(np.all((area * areas(x[rows])[:, None]).sum(axis=2) >= -1e-16))
            self.assertEqual(sorted(seen), list(range(len(x))))


@unittest.skipUnless(find_spec("igl"), "requires libigl")
class GeometricDistanceTests(unittest.TestCase):
    def test_bad_reference(self):
        p = np.eye(3)
        for f in ([[0, 1, 1]], [[0, 1, -1]], [[0, 1, 3]], [[0, 1, 1.5]], [[0, 1]], []):
            with self.subTest(f=f), self.assertRaises(ValueError):
                Reference(p, f)
        p[1, 1] = np.nan
        with self.assertRaises(ValueError):
            Reference(p, [[0, 1, 2]])

    def test_diagonal_flip_in_a_nonplanar_quad(self):
        p = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0.7, 0.6, 0.2], [0, 1, 0]])
        a = Reference(p, [[0, 1, 2], [0, 2, 3]])
        b = Reference(p, [[0, 1, 3], [1, 2, 3]])
        for u, v in ((a, b), (b, a)):
            self.assertLess(u.directed(v)["distance"], 0.14)
            with self.assertRaisesRegex(ValueError, "continuous deviation"):
                directed(u, v, 0.14, {})
            r = directed(u, v, 0.15, {"max_uncertainty": 1e-5})
            w = r["witness"]
            self.assertLessEqual(r["distance_upper_bound"] - w["distance"], 1e-5)
            self.assertGreater(w["distance"], 0.14)
            self.assertLessEqual(r["distance_upper_bound"], 0.15)
            self.assertAlmostEqual(
                np.linalg.norm(np.subtract(w["source_point"], w["target_point"])), w["distance"]
            )
            i, j = np.intersect1d(*u.f)
            lam = np.linspace(0, 1, 30001)[:, None]
            ref = v.query((1 - lam) * p[i] + lam * p[j])[0].max()
            self.assertGreaterEqual(r["distance_upper_bound"], ref)
            self.assertAlmostEqual(r["distance"], u.directed(v)["distance"])

    def test_hidden_hole_and_direction(self):
        a = grid([0, 1], [0, 1])
        b = grid([0, 0.17, 0.29, 1], [0, 0.51, 0.63, 1], True)
        self.assertLess(a.directed(b)["distance"], 1e-14)
        with self.assertRaisesRegex(ValueError, "continuous deviation"):
            directed(a, b, 0.01, {})
        r = directed(a, b, 0.061, {"max_uncertainty": 1e-4})
        self.assertGreaterEqual(r["distance_upper_bound"], 0.06)
        self.assertGreater(r["witness"]["distance"], 0.0599)
        self.assertLessEqual(r["witness"]["distance"], 0.06 + 1e-15)
        self.assertLess(directed(b, a, 0, {})["distance_upper_bound"], 1e-12)

    def test_coplanar_nonmatching_facets_and_budget(self):
        a = grid([0, 1], [0, 1])
        b = grid([0, 0.17, 0.29, 1], [0, 0.51, 0.63, 1])
        with patch.object(surface_distance, "_BATCH", 5):
            out = directed(a, b, 0, {"max_uncertainty": 0})
        self.assertLessEqual(out["distance_upper_bound"], out["roundoff_allowance"])
        self.assertGreater(out["deepest_subdivision"], 1)
        for controls, reason in [
            ({"max_depth": 0}, "unresolved"),
            ({"max_patches": 1}, "budget"),
            ({"max_patches": 5}, "budget"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                directed(a, b, 0, controls)

    def test_parallel_planes_and_large_offsets(self):
        p = np.array([[0, 0, 0], [2, 3, 5], [5, 9, 13], [3, 6, 8]], dtype=float)
        for s, shift in ((0.001, 0), (1, 1000000000), (1000, -1000000)):
            a = Reference(p * s + shift, [[0, 1, 2], [0, 2, 3]])
            b = Reference(p * s + shift, [[0, 1, 3], [1, 2, 3]])
            r = directed(a, b, 0, {"max_uncertainty": 0})
            self.assertLessEqual(r["distance_upper_bound"], r["roundoff_allowance"])
        a = grid([0, 1], [0, 1])
        b = Reference(a.p + [0, 0, 0.125], a.f)
        r = directed(a, b, 0.125, {"max_uncertainty": 0, "max_depth": 0})
        self.assertAlmostEqual(r["distance_upper_bound"], 0.125)
        self.assertEqual(r["patches"], 2)
        with self.assertRaisesRegex(ValueError, "sampled deviation"):
            directed(a, b, 0.124, {})
