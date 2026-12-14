"""CORE-06D preflight feedback: local reductions, bounded retries and replay."""
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.collision import TriangleContactError
from eonmesh.layer_feedback import repair_core, settings, verify_feedback


def fixture():
    base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    other = base+[0., 0., 1.]
    separate = base+[4., 0., 0.]
    p = np.vstack((base, other, separate))
    f = np.array([[0, 2, 1], [3, 4, 5], [6, 7, 8]])
    tags = np.array([3, 3, 3])
    d = np.vstack((np.tile([0., 0., 1.], (3, 1)),
                   np.tile([0., 0., -1.], (3, 1)),
                   np.tile([0., 0., 1.], (3, 1))))
    return p, f, tags, d, np.full(9, .5)


def config():
    return {"shrink_factor": .5, "min_fraction": .4, "max_retries": 3,
            "max_neighbor_ratio": 1.5}


def contact_fixture_check(points, faces, context="surface"):
    # Controlled backend double for deterministic orchestration tests:
    # the first two triangles coincide at the manufactured failed offset.
    a = points[faces]
    if len(a) >= 2:
        first, second = a[:2]
        if np.array_equal(first[np.lexsort(first.T)], second[np.lexsort(second.T)]):
            raise TriangleContactError(context, 0, 1)


class CoreFeedbackTests(unittest.TestCase):
    def test_structured_contact_compatible_with_existing_errors(self):
        exc = TriangleContactError("fixture", 9, 2)
        self.assertIsInstance(exc, ValueError)
        self.assertEqual(exc.triangles, (2, 9))
        self.assertEqual(exc.context, "fixture")
        self.assertEqual(str(exc), "fixture: intersection or contact between triangles 2 and 9")

    def test_local_reduction_keeps_unaffected_component_and_inputs(self):
        args = fixture()
        before = [a.copy() for a in args]
        with patch("eonmesh.layer_feedback.check_intersections", side_effect=contact_fixture_check) as check:
            result = repair_core(*args, config())
            self.assertEqual(check.call_count, 3)
        np.testing.assert_array_equal(result.thickness, [.25]*6+[.5]*3)
        self.assertEqual(result.report["retries"], 1)
        self.assertEqual(result.report["operations"][0]["triangles"], [0, 1])
        self.assertEqual(result.report["operations"][0]["directly_reduced_nodes"], list(range(6)))
        self.assertEqual(result.report["operations"][0]["reduced_node_count"], 6)
        self.assertFalse(result.report["volume_mesh_checked"])
        for a, b in zip(args, before):
            np.testing.assert_array_equal(a, b)

    def test_replay_rechecks_only_failed_pair_and_final_surface(self):
        args = fixture()
        cfg = config()
        with patch("eonmesh.layer_feedback.check_intersections", side_effect=contact_fixture_check):
            result = repair_core(*args, cfg)
        with patch("eonmesh.layer_feedback.check_intersections", side_effect=contact_fixture_check) as check:
            receipt = verify_feedback(*args, cfg, result)
            self.assertEqual([len(c.args[1]) for c in check.call_args_list], [3, 2, 3])
            self.assertTrue(receipt["contact_witnesses_checked"])
            self.assertFalse(receipt["candidate_search_repeated"])
            bad = deepcopy(result.report)
            bad["operations"][0]["triangles"] = [0, 2]
            with self.assertRaisesRegex(ValueError, "not a collision"):
                verify_feedback(*args, cfg, replace(result, report=bad))
            bad = deepcopy(result.report)
            bad["operations"][0]["reduced_node_count"] = 1
            with self.assertRaisesRegex(ValueError, "reduction differs"):
                verify_feedback(*args, cfg, replace(result, report=bad))
            with self.assertRaisesRegex(ValueError, "output differs"):
                verify_feedback(*args, cfg, replace(result, thickness=result.thickness+.01))

    def test_orientation_feedback_precedes_collision_search(self):
        p = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.],
                      [3.,0.,0.], [4.,0.,0.], [3.,1.,0.]])
        f = np.array([[0,1,2], [3,4,5]])
        tags = np.array([3,1])
        d = np.array([[0.,0.,1.], [-1.,0.,0.], [0.,0.,1.]])
        args = (p, f, tags, d, np.full(3, 1.2))
        with patch("eonmesh.layer_feedback.check_intersections") as check:
            result = repair_core(*args, config())
            self.assertEqual(check.call_count, 2)
            self.assertEqual(result.report["operations"][0]["kind"], "orientation")
            self.assertEqual(result.report["operations"][0]["triangles"], [0])
            np.testing.assert_array_equal(result.thickness, [.6]*3)
            np.testing.assert_array_equal(result.inner[3:], p[3:])
            verify_feedback(*args, config(), result)

    def test_budget_minimum_and_unclassified_errors_fail_closed(self):
        args = fixture()
        with patch("eonmesh.layer_feedback.check_intersections", side_effect=contact_fixture_check):
            with self.assertRaisesRegex(ValueError, "retry budget"):
                repair_core(*args, {**config(), "max_retries": 0})
            with self.assertRaisesRegex(ValueError, "minimum thickness fraction"):
                repair_core(*args, {**config(), "min_fraction": .6})
        with patch("eonmesh.layer_feedback.check_intersections",
                   side_effect=[None, ValueError("backend unavailable")]) as check:
            with self.assertRaisesRegex(ValueError, "backend unavailable"):
                repair_core(*args, config())
            self.assertEqual(check.call_count, 2)
        with patch("eonmesh.layer_feedback.check_intersections",
                   side_effect=TriangleContactError("source", 0, 1)) as check:
            with self.assertRaises(TriangleContactError):
                repair_core(*args, config())
            self.assertEqual(check.call_count, 1)

    def test_already_capped_initial_and_invalid_controls(self):
        args = fixture()
        with patch("eonmesh.layer_feedback.check_intersections", side_effect=contact_fixture_check):
            result = repair_core(*args, config(), initial=np.full(9,.2))
            self.assertEqual(result.report["retries"], 0)
            np.testing.assert_array_equal(result.thickness, np.full(9,.2))
        for options in ({"max_retries": True}, {"max_retries": 21}, {"shrink_factor": 1},
                        {"min_fraction": 0}, {"max_neighbor_ratio": .9}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                settings(options)
        with self.assertRaisesRegex(ValueError, "initial cap"):
            repair_core(*args, config(), initial=np.full(9, .6))

    @unittest.skipUnless(find_spec("igl"), "requires actual CGAL collision backend")
    def test_real_cgal_contact_recovery(self):
        args = fixture()
        result = repair_core(*args, config())
        self.assertEqual(result.report["retries"], 1)
        np.testing.assert_array_equal(result.thickness, [.25]*6+[.5]*3)
        self.assertEqual(result.report["operations"][0]["kind"], "contact")
        self.assertTrue(verify_feedback(*args, config(), result)["final_core_surface_checked"])


if __name__ == "__main__":
    unittest.main()
