"""Exact intersection oracles and one-pass P0/P1 assembly invariants."""

import unittest
from fractions import Fraction
from importlib.util import find_spec
from itertools import combinations
from unittest.mock import patch

import numpy as np

from eonmesh import conservative_projection as reference
from eonmesh import conservative_remap as remap
from eonmesh import exact_overlap as exact
from eonmesh import p1_projection as p1
from eonmesh import projection_audit
from tests.test_conservative_remap import split


def triple_vertices(a, b):
    """Independent Cramer oracle on small integer cells with bounded products."""
    planes = []
    for tet in (a, b):
        for i in range(4):
            x, y, z = np.delete(tet, i, axis=0)
            n = np.cross(y - x, z - x)
            if n @ (tet[i] - x) > 0:
                n = -n
            planes.append([*n, n @ x])
    planes = np.asarray(planes, dtype=np.int64)
    triples = planes[list(combinations(range(8), 3))]
    x, y, z = triples[:, :, :3].swapaxes(0, 1)
    cofactors = np.stack([np.cross(y, z), np.cross(z, x), np.cross(x, y)], axis=1)
    det = np.einsum("ij,ij->i", x, cofactors[:, 0])
    nums = np.einsum("ki,kij->kj", triples[:, :, 3], cofactors)
    sides = nums @ planes[:, :3].T - det[:, None] * planes[:, 3]
    keep = ((det > 0) & (sides.max(axis=1) <= 0)) | ((det < 0) & (sides.min(axis=1) >= 0))
    return sorted(
        {tuple(Fraction(int(v), int(d)) for v in p) for p, d in zip(nums[keep], det[keep])}
    )


class EdgePlaneIntersection(unittest.TestCase):
    def test_full_vertex_count_and_permutations(self):
        a = np.array([[-8, 1, -2], [2, -6, -3], [-9, 3, 0], [3, 2, -3]])
        b = np.array([[-4, -3, -3], [-9, 6, 0], [8, -1, 8], [-1, 0, -6]])
        vertices = triple_vertices(a, b)
        self.assertEqual(len(vertices), 12)
        for scale in (2.0**-40, 1.0, 2.0**40):
            origin = np.array([13, -11, 5]) * scale
            for s, t in ((a, b), (b[::-1], a[[2, 0, 3, 1]])):
                x, y = s * scale + origin, t * scale + origin
                v, f, w, total = exact.intersection(x, y, origin, scale)
                np.testing.assert_array_equal(v, np.asarray(vertices, dtype=float))
                self.assertEqual(f.shape, (20, 3))
                self.assertTrue((w > 0).all())
                self.assertEqual(total, 15.925639684843198 * scale**3)
                self.assertAlmostEqual(w.sum() / total, 1)

    def test_small_integer_cells_against_plane_triples(self):
        rng = np.random.default_rng(890)
        tested = 0
        for _ in range(125):
            a, b = rng.integers(-8, 9, size=(2, 4, 3), dtype=np.int64)
            if any(abs(np.linalg.det(t[1:] - t[0])) < 0.5 for t in (a, b)):
                continue
            vertices = triple_vertices(a, b)
            got = exact.intersection(a, b, np.zeros(3), 1.0)
            if len(vertices) < 4:
                self.assertIsNone(got)
                continue
            v = np.asarray(vertices, dtype=float)
            if np.linalg.matrix_rank(v - v[0]) < 3:
                self.assertIsNone(got)
                continue
            np.testing.assert_array_equal(got[0], v)
            self.assertEqual(len(got[1]), 2 * len(v) - 4)
            self.assertTrue((got[2] > 0).all())
            tested += 1
        self.assertGreater(tested, 40)

    def test_filter_preserves_tiny_overlap_and_conditioning_gate(self):
        x = np.vstack((np.zeros(3), np.eye(3)))
        touching = np.vstack((x[1:], np.ones(3)))
        d = 2.0**-43
        subnormal = x.copy()
        subnormal[0, 0] = np.nextafter(0.0, 1.0)
        thin = x.copy()
        thin[3, 2] = 1e-10
        targets = np.stack([touching, touching - d, x + [1 - d, 0, 0], subnormal, thin + 0.375])
        volumes = np.abs(np.linalg.det(targets[:, 1:] - targets[:, :1])) / 6
        separated = exact.face_separator(x[None], targets, np.array([1 / 6]), volumes)
        self.assertEqual([separated(0, j) for j in range(5)], [True, False, False, False, False])


@unittest.skipUnless(find_spec("scipy"), "requires SciPy intersection hulls")
class StreamedProjection(unittest.TestCase):
    def test_cross_mass_and_cell_map_share_each_accepted_pair(self):
        old, new = split(0.4), split(0.6)
        with (
            patch.object(
                remap, "_intersection_geometry", wraps=remap._intersection_geometry
            ) as hull,
            patch.object(p1, "_intersection_geometry", side_effect=AssertionError("second search")),
        ):
            mapping = p1.build_projection(*old, *new)
        self.assertEqual(mapping.candidate_pairs, 4)
        self.assertEqual(hull.call_count, 3)
        np.testing.assert_array_equal(mapping.source_cell, [0, 1, 1])
        np.testing.assert_array_equal(mapping.target_cell, [0, 0, 1])
        self.assertFalse(mapping.blocks.flags.writeable)
        for i, j, block in zip(mapping.source_cell, mapping.target_cell, mapping.blocks):
            np.testing.assert_array_equal(
                block, p1.cross_mass(old[0][old[1][i]], new[0][new[1][j]])
            )
        # Reusing an external map must still recheck its geometry.
        with patch.object(p1, "cross_mass", wraps=p1.cross_mass) as replay:
            p1.project(*old, *new, old[0], overlap=mapping)
        self.assertEqual(replay.call_count, 3)

    def test_reference_and_audit_search_once_each(self):
        x, t, _ = split(0.4)
        y, u, _ = split(0.6)
        args = (x, t, y, u, x**2)
        with patch.object(
            remap, "_intersection_geometry", wraps=remap._intersection_geometry
        ) as hull:
            result, report = reference.project(*args)
            self.assertEqual(hull.call_count, 3)
            self.assertEqual(report["intersection_pairs"], 3)
            with patch.object(
                reference, "_basis", side_effect=AssertionError("shared integration")
            ):
                projection_audit.audit(*args, result)
            self.assertEqual(hull.call_count, 6)

    def test_pair_and_intersection_limits_fire_before_accumulation(self):
        old, new = split(0.4), split(0.6)
        with self.assertRaisesRegex(ValueError, "candidate-pair budget"):
            remap.build_map(*old, *new, max_pairs=3)
        args = (*old[:2], *new[:2])
        for degree in (0, 1):
            cfg = {"degree": degree, "max_intersections": 1}
            a = np.ones(len(old[1 - degree]))
            for method, fields in ((reference.project, (a,)), (projection_audit.audit, (a, a))):
                with (
                    patch.object(
                        remap, "_intersection_geometry", wraps=remap._intersection_geometry
                    ) as hull,
                    self.assertRaisesRegex(ValueError, "intersection budget"),
                ):
                    method(*args, *fields, cfg)
                self.assertEqual(hull.call_count, 2)


if __name__ == "__main__":
    unittest.main()
