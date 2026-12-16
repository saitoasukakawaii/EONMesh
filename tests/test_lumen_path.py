"""CORE-07M: check the full polyline, including isolated wall contacts."""
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.lumen_path import audit_paths

if __package__:
    from .branch_case import duct, tree_paths
else:
    from branch_case import duct, tree_paths


class LumenTests(unittest.TestCase):
    def run_path(self, *extra, endpoint=-5):
        doc = tree_paths()
        path = doc["paths"][1]
        path["points"][-1:] = [*extra, [endpoint, 0, 1]]
        path["radii_mm"].extend([1.] * len(extra))
        return refine_from_centerlines(*duct(tree=True), doc, radius=.003,
                                       match_tolerance=.0001, max_edges=4)

    @patch("eonmesh.centerline_tree.refine_junction")
    def test_interior_samples_with_exterior_chord(self, refine):
        with self.assertRaisesRegex(ValueError, "outlet 101 segment 2.*boundary tag 3"):
            self.run_path([0,-3,1])
        refine.assert_not_called()

    def test_tangent_and_just_inside(self):
        with self.assertRaisesRegex(ValueError, "boundary tag 3"):
            self.run_path([0,-2,1], [-2,0,1])
        d = np.nextafter(2., 0.)
        _, report = self.run_path([0,-d,1], [-d,0,1])
        self.assertEqual(report["lumen_audit"]["checked_segments"], 10)

    def test_endpoint_tolerance_does_not_extend_lumen(self):
        with self.assertRaisesRegex(ValueError, "boundary tag 101"):
            self.run_path(endpoint=-5.01)
        _, report = self.run_path(endpoint=-4.99)
        self.assertTrue(report["lumen_audit"]["continuous_tet4_coverage"])

    def test_interior_cap_visit(self):
        with self.assertRaisesRegex(ValueError, "boundary tag 101"):
            self.run_path([-5,.1,1])

    def test_internal_face_vs_solid_interface(self):
        p = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]])
        t = np.array([[0,1,2,3],[0,2,1,4]])
        paths = {101:np.array([[.2,.2,.2],[.2,.2,-.2]])}
        report = audit_paths(p, t, np.array([10,10]), {}, paths)
        self.assertEqual(report["candidate_pairs"], 2)
        with self.assertRaisesRegex(ValueError, "boundary tag 3"):
            audit_paths(p, t, np.array([10,20]), {(0,1,2):3}, paths)

    def test_interval_gap_without_boundary_labels(self):
        p = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
        with self.assertRaisesRegex(ValueError, "gap in fluid"):
            audit_paths(np.vstack([p, p+[2,0,0]]), np.arange(8).reshape(2,4),
                        np.array([10,10]), {}, {101:np.array([[.1,.1,.1],[2.1,.1,.1]])})
