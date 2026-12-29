"""Continuously swept triangles, including legal and illegal adjacency."""

import unittest
from importlib.util import find_spec
from itertools import combinations

import numpy as np

from eonmesh.ale_motion import frames, segment_minimum
from eonmesh.quality import analyze
from eonmesh.swept_contact import (
    _EPS,
    SweptContactError,
    _candidates,
    check_swept,
    settings,
)

TRI = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]])
PAIR = np.arange(6).reshape(2, 3)


def crossing():
    t = np.arange(8).reshape(2, 4)
    one = np.eye(4)[:, 1:] * 0.125
    p = np.vstack([one, one + [2, 0.01, 0.02]])
    d = np.zeros_like(p)
    d[:4, 0], d[4:, 0] = 3.1, -2.9
    return p, t, d


class SweptTests(unittest.TestCase):
    def test_rigid_pieces_can_cross_at_unit_swept_jacobian(self):
        p, t, d = crossing()
        a = analyze(p, t, [10, 10])
        jac, _ = segment_minimum(p, p + d, t, a.volumes)
        np.testing.assert_allclose(jac, 1)
        for f in (0, 0.5, 1):
            x = p + f * d
            self.assertEqual(check_swept(x, x, a.faces)["shared_edge"], 12)
        with self.assertRaises(SweptContactError) as info:
            check_swept(p, p + d, a.faces)
        lo, hi = info.exception.interval
        self.assertLessEqual(lo, 0.3175)
        self.assertGreaterEqual(hi, 0.3175)
        self.assertLess(hi - lo, 1e-7)
        i, j = info.exception.triangles
        self.assertNotEqual(a.owners[i], a.owners[j])

    @unittest.skipUnless(find_spec("scipy"), "motion requires scipy")
    def test_fixed_topology_and_face_transport_check_every_segment(self):
        from eonmesh.ale_transport import FaceBalance

        p, t, d = crossing()
        it = frames(p, t, [10, 10], np.arange(8), np.stack([0 * d, d]))
        self.assertEqual(next(it)[-1]["swept_contact"]["triangles"], 8)
        with self.assertRaisesRegex(SweptContactError, "motion step 2"):
            next(it)
        balance = FaceBalance(p, t, fluid_components=2)
        with self.assertRaisesRegex(SweptContactError, "ALE boundary"):
            balance.geometry(p, p + d, 0 * p, 0.5)

    def test_shared_edge_and_vertex_fold_without_triangle_collapse(self):
        f = 0.314159
        for extra, indices in (
            ([[0.2, 0.4, -f]], [1, 3, 0]),
            ([[0.2, 0.5, -f], [0.5, 0.2, -f]], [4, 0, 3]),
        ):
            p = np.vstack([TRI, extra])
            q = p.copy()
            q[3:, 2] += 1
            faces = [[2, 1, 0], indices]
            check_swept(p, p, faces)
            check_swept(q, q, faces)
            with self.assertRaises(SweptContactError) as info:
                check_swept(p, q, faces)
            self.assertEqual(info.exception.triangles, (0, 1))
            # Crossing the plane on the opposite side of the common edge is legal.
            p[3:, 1] *= -1
            q[3:, 1] *= -1
            result = check_swept(p, q, faces)
            self.assertEqual(result["shared_vertex"] + result["shared_edge"], 1)

    def test_instant_coplanar_graze_and_close_pass(self):
        f = np.sqrt(2) / 5
        p = np.vstack([TRI, [[1, -f, 0], [2, -f, 0], [2, 1 - f, 0]]])
        q = p.copy()
        q[3:, 1] += 1
        # A rotation defeats a coordinate-axis gap test for the close pass.
        rotation = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0], [0, 0, 1]])
        with self.assertRaises(SweptContactError) as info:
            check_swept(p @ rotation, q @ rotation, PAIR)
        a, b = info.exception.interval
        self.assertTrue(a <= f <= b)
        p[3:, 0] += 1e-9
        q[3:, 0] += 1e-9
        for size in (1e-180, 1.0, 1e180):
            report = check_swept(size * (p @ rotation), size * (q @ rotation), PAIR)
            self.assertEqual(report["candidate_pairs"], 1)

    def test_edge_intersection_no_vertex_contact(self):
        a = [[-1, 0, 0], [1, 0, 0], [0, 0, -1]]
        b = [[0, -1, 0], [0, 1, 0], [0, 0, 1]]
        p = np.vstack([a, b]).astype(float)
        with self.assertRaises(SweptContactError):
            check_swept(p, p, PAIR)
        q = p.copy()
        q[3:, 2] += 1
        with self.assertRaises(SweptContactError):
            check_swept(q, p, PAIR)
        p[3:, 2] += 1e-10
        check_swept(q, p, PAIR)

    def test_swept_boxes_overlap_at_different_times(self):
        p = np.vstack([TRI, TRI + [2.1, 0, 0]])
        q = p + [9.0, 0.0, 0.0]
        self.assertEqual(check_swept(p, q, PAIR)["candidate_pairs"], 0)

    def test_individual_collapse_and_subdivision(self):
        q = TRI.copy()
        q[2, 1] = -2
        with self.assertRaisesRegex(SweptContactError, "collapse"):
            check_swept(TRI, q, [[2, 0, 1]])
        q = TRI @ np.array([[-0.8, -0.6, 0], [0.6, -0.8, 0], [0, 0, 1]])
        with self.assertRaisesRegex(SweptContactError, "collapse"):
            check_swept(TRI, q, [[0, 1, 2]], max_depth=0)
        self.assertEqual(check_swept(TRI, q, [[0, 1, 2]])["deepest_subdivision"], 1)
        with self.assertRaisesRegex(ValueError, "interval budget"):
            check_swept(TRI, q, [[0, 1, 2]], max_tests=2)

    def test_broad_phase_matches_brute_force_on_odd_tree(self):
        rng = np.random.default_rng(735)
        coords = rng.normal(size=(2, 243, 3))
        faces = np.arange(243).reshape(-1, 3)
        pairs = np.sort(np.vstack(list(_candidates(coords, faces, 10000))), axis=1)
        lo, hi = coords[:, faces].min(axis=2), coords[:, faces].max(axis=2)
        expected = {
            (i, j)
            for i, j in combinations(range(len(faces)), 2)
            if not (
                np.any(np.all(hi[:, i] + _EPS < lo[:, j], axis=0))
                or np.any(np.all(hi[:, j] + _EPS < lo[:, i], axis=0))
            )
        }
        self.assertEqual(len(pairs), len(expected))
        self.assertEqual(set(map(tuple, pairs)), expected)

    def test_input_checks_and_pair_budget(self):
        for bad in (
            dict(max_depth=True),
            dict(max_pairs=-1),
            dict(budget=1),
            dict(max_tests=1.0),
            dict(max_depth=37),
        ):
            with self.assertRaises(ValueError):
                settings(bad)
        for bad in ([[0, 1, 2], [1, 0, 2]], [[1, 2, 2]], [[0, 1.0, 2]], [[-1, 1, 2]], []):
            with self.assertRaises(ValueError):
                check_swept(TRI, TRI, bad)
        for bad in (TRI[:, :2], TRI + np.nan, TRI.astype(complex)):
            with self.assertRaises(ValueError):
                check_swept(TRI, bad, [[0, 1, 2]])
        p, t, d = crossing()
        with self.assertRaisesRegex(ValueError, "pair budget"):
            check_swept(p, p, analyze(p, t, [10, 10]).faces, max_pairs=1)
