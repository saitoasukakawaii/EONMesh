"""CORE-06E: source-bound integration controls and column identity regression."""
import unittest

import numpy as np

from eonmesh.layer_feedback_bundle import column_targets, controls
from eonmesh.layer_thickness import audit, enabled
from eonmesh.surface_layers import settings


class FeedbackBundleTests(unittest.TestCase):
    def test_opt_in_policy_and_combined_minimum(self):
        cfg = dict(thickness=.2, layers=2, feedback_guard={},
                   clearance_guard={"min_fraction": .6})
        self.assertTrue(enabled(cfg))
        settings(cfg)
        policy = controls(cfg, 1.5)
        self.assertEqual(policy["min_fraction"], .6)
        self.assertEqual(policy["max_neighbor_ratio"], 1.5)
        self.assertEqual(policy["max_retries"], 8)
        for guard in (None, {"max_retries": True}, {"max_neighbor_ratio": 2},
                      {"shrink_factor": 1.}, {"min_fraction": 0}):
            with self.subTest(guard=guard), self.assertRaises(ValueError):
                settings(dict(thickness=.2, layers=2, feedback_guard=guard))
        self.assertFalse(enabled(dict(thickness=.2, layers=2)))

    def test_column_endpoint_mapping_not_just_thickness_magnitude(self):
        p = np.array([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.],
                      [0.,0.,.5],[1.,0.,.5],[0.,1.,.5],
                      [0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        w = np.array([[0,1,2,3,4,5],[3,4,5,6,7,8]])
        actual = column_targets(p, w, 2, np.array([8,6,7]),
                                np.array([2,0,1]), np.array([.3,.1,.2]))
        np.testing.assert_array_equal(actual, [.1,.2,.3])
        with self.assertRaisesRegex(ValueError, "endpoint identities"):
            column_targets(p, w, 2, np.array([8,6,7]),
                           np.array([0,2,1]), np.ones(3))
        with self.assertRaisesRegex(ValueError, "endpoint identities"):
            column_targets(p, w, 2, np.array([5,6,7]),
                           np.array([2,0,1]), np.ones(3))

    def test_feedback_cannot_use_evidence_free_legacy_thickness_audit(self):
        with self.assertRaisesRegex(ValueError, "source-bound"):
            audit(None, None, None, dict(thickness=.2, layers=2, feedback_guard={}), 1.)


if __name__ == "__main__":
    unittest.main()
