"""Bounded centerline-driven passes with a fresh output edge audit."""
from itertools import combinations
import json
import unittest

import numpy as np

from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.quality import analyze

if __package__:
    from .branch_case import cross_paths, duct, tree_paths
else:
    from branch_case import cross_paths, duct, tree_paths


class AdaptationTests(unittest.TestCase):
    def run_cross(self, *, size=.0002, quality=.01, radius=.003, maximum=.003, **opts):
        return refine_from_centerlines(
            *duct(cross=True), cross_paths(), radius=radius, match_tolerance=.0001,
            max_edges=4, min_quality=quality, prefix_tolerance=.00005,
            allow_multifurcation=True, adaptation={"max_passes":3, **opts},
            sizing=dict(min_size=size, max_size=maximum, samples_per_diameter=4))

    def test_final_pass_convergence(self):
        mesh, report = self.run_cross(size=.0014, max_passes=4)
        audit = report["adaptation"]
        self.assertEqual(len(audit["passes"]), 4)
        self.assertGreater(audit["passes"][-1]["oversized_edges"], 0)
        self.assertEqual(audit["stop_reason"], "converged")
        self.assertTrue(audit["converged"])
        self.assertEqual(audit["final"]["oversized_edges"], 0)
        self.assertLessEqual(audit["final"]["max_length_over_target"], 1.)
        self.assertEqual(report["final_cells"], len(mesh["tets"]))
        json.dumps(report, allow_nan=False)

    def test_independent_residual_on_full_duct(self):
        # One junction covering every cell, uniform target. Count all
        # non-surface edges directly from the returned connectivity.
        h = .001
        mesh, report = self.run_cross(size=h, maximum=h, radius=.1, relative_tolerance=.1)
        self.assertEqual(report["marked_cells"], 432)
        edges = {e for t in mesh["tets"] for e in combinations(sorted(t), 2)}
        for face, _ in mesh["boundary"]:
            edges.difference_update(combinations(sorted(face), 2))
        p = mesh["points"]
        ratios = np.array([np.linalg.norm(p[i]-p[j])/h for i,j in edges])
        audit = report["adaptation"]
        self.assertEqual(audit["stop_reason"], "pass_limit")
        self.assertFalse(audit["converged"])
        self.assertEqual(audit["final"]["eligible_edges"], len(edges))
        self.assertEqual(audit["final"]["oversized_edges"], np.count_nonzero(ratios > 1.1))
        self.assertAlmostEqual(audit["final"]["max_length_over_target"], ratios.max())

    def test_budget_and_no_partial_star(self):
        for cap in (432, 433, 438, 440):
            mesh, report = self.run_cross(max_cells=cap)
            self.assertEqual(report["adaptation"]["stop_reason"], "cell_limit")
            self.assertLessEqual(len(mesh["tets"]), cap)
            self.assertEqual(len(mesh["tets"]), 432+sum(len(s["cells"]) for s in report["splits"]))
            a = analyze(mesh["points"], mesh["tets"], mesh["regions"])
            self.assertAlmostEqual(a.volumes.sum()*1e9, 72.)
            self.assertEqual({tuple(sorted(f)) for f in a.faces}, set(duct(cross=True)[3]))

    def test_stall_and_already_satisfied(self):
        _, report = self.run_cross(quality=.99)
        self.assertEqual(report["adaptation"]["stop_reason"], "stalled")
        self.assertFalse(report["adaptation"]["converged"])
        _, report = self.run_cross(size=.0016, max_cells=432)
        self.assertTrue(report["adaptation"]["converged"])
        self.assertEqual(report["adaptation"]["passes"], [])

    def test_nested_branches_and_pass_local_ids(self):
        mesh, report = refine_from_centerlines(
            *duct(tree=True), tree_paths(), radius=.003, match_tolerance=.0001, max_edges=4,
            sizing=dict(min_size=.0002, max_size=.001, samples_per_diameter=4),
            adaptation=dict(max_passes=3))
        self.assertEqual([j["split_count"] for j in report["junctions"]], [12,12])
        for i, step in enumerate(report["adaptation"]["passes"]):
            splits = [s for s in report["splits"] if s["pass_index"] == i]
            ids = [c for s in splits for c in s["cells"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertLess(max(ids), step["input_cells"])
            self.assertEqual(step["input_cells"]+len(ids), step["output_cells"])
            self.assertEqual(step["split_count"], len(splits))
        self.assertEqual(len(mesh["points"]), 225+len(report["splits"]))

    def test_invalid_controls(self):
        for options in (dict(max_passes=True), dict(max_passes=33), dict(max_cells=431),
                        dict(max_cells=50001), dict(relative_tolerance=-.1),
                        dict(relative_tolerance=np.nan), dict(other=2)):
            with self.assertRaises(ValueError):
                self.run_cross(**options)
        with self.assertRaisesRegex(ValueError, "requires centerline sizing"):
            refine_from_centerlines(*duct(tree=True), tree_paths(), radius=.003,
                                    match_tolerance=.0001, adaptation=dict(max_passes=2))
