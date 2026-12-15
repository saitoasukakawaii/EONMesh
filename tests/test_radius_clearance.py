"""Continuous radius clearance on closed triangle features and open caps."""
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.radius_clearance import _penetrates

if __package__:
    from .branch_case import cross_paths, duct, tree_paths
    from .test_centerline_tree import tagged
else:
    from branch_case import cross_paths, duct, tree_paths
    from test_centerline_tree import tagged


class RadiusTests(unittest.TestCase):
    def run_case(self, lines, tolerance=0., cross=False):
        return refine_from_centerlines(
            *duct(tree=not cross, cross=cross), lines, radius=.003, max_edges=4,
            match_tolerance=.0001, radius_tolerance=tolerance,
            prefix_tolerance=.00005 if cross else 0., allow_multifurcation=cross)

    def test_open_caps_and_exact_tangency(self):
        _, report = self.run_case(tree_paths())
        result = report["lumen_audit"]["radius_clearance"]
        self.assertEqual(result["checked_segments"], 8)
        self.assertEqual(result["wall_triangles"], 368)
        self.assertGreater(result["candidate_pairs"], 0)

    @patch("eonmesh.centerline_tree.refine_junction")
    def test_one_ulp_oversize_before_refinement(self, refine):
        doc = tree_paths()
        doc["paths"][1]["radii_mm"][-1] = np.nextafter(1., 2.)
        with self.assertRaisesRegex(ValueError, "outlet 101 segment 1: radius exceeds"):
            self.run_case(doc)
        refine.assert_not_called()

    def test_between_samples_near_reentrant_corner(self):
        doc = tree_paths()
        path = doc["paths"][1]
        path["points"][-1:-1] = [[0,-1.5,1], [-1.5,0,1]]
        path["radii_mm"] = [.4]*5
        # Both new samples have 1 mm clearance. The chord passes within
        # sqrt(2)/4 mm of the vertical edge at (-1,-1).
        with self.assertRaisesRegex(ValueError, "outlet 101 segment 2: radius exceeds"):
            self.run_case(doc)
        self.run_case(doc, .00005)

    def test_noisy_multifurcation(self):
        with self.assertRaisesRegex(ValueError, "radius exceeds"):
            self.run_case(cross_paths(), cross=True)
        _, report = self.run_case(cross_paths(), .000011, cross=True)
        self.assertEqual(report["lumen_audit"]["radius_clearance"]["checked_segments"], 9)

    def test_tagged_si_and_validation(self):
        data = tagged()
        with self.assertRaisesRegex(ValueError, "radii"):
            self.run_case(data)
        data.radius = np.full(len(data.points), .001)
        self.run_case(data)
        data.radius[-1] = .0011
        with self.assertRaisesRegex(ValueError, "outlet 102.*radius exceeds"):
            self.run_case(data)
        for invalid in (-1, True, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "radius_tolerance"):
                self.run_case(data, invalid)

    def test_triangle_features_and_taper(self):
        tri = [(0,0,0), (20,0,0), (0,20,0)]
        for point in [(5,5,5), (5,-3,4), (-3,-4,0)]:
            self.assertFalse(_penetrates(tri, point, point, 5, 5))
            self.assertTrue(_penetrates(tri, point, point, 6, 6))
        # Closest vertex at t=.5, but the growing radius first penetrates
        # after the midpoint. Both endpoints and the midpoint fit.
        start, end = (-4,-1,-5), (-4,-1,5)
        self.assertTrue(_penetrates(tri, start, end, 2, 6))
        self.assertFalse(_penetrates(tri, start, end, -7, 6))
