"""Bounded multiround edge search on small manufactured geometry."""
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.edge_coarsening import coarsen_edges
from eonmesh.edge_contraction import ContractionRejected
from eonmesh.quality import analyze


def fixture():
    p = np.array([[0., 0., 0.], [1., 0., 0.], [.5, np.sqrt(3)/2, 0.],
                  [.5, np.sqrt(3)/6, np.sqrt(2/3)]])
    p = np.vstack((p, p.mean(axis=0)))
    p = np.vstack((p, .98*p[4]+.02*p[0]))
    coarse = np.array([[4, 1, 2, 3], [0, 4, 2, 3],
                       [0, 1, 4, 3], [0, 1, 2, 4]])
    fine = []
    for row in coarse:
        if 0 in row and 4 in row:
            a, b = row.copy(), row.copy()
            a[a == 0] = 5
            b[b == 4] = 5
            fine.extend((a, b))
        else:
            fine.append(row.copy())
    return p, np.asarray(fine), np.full(len(fine), 10)


class EdgeCoarseningTests(unittest.TestCase):
    def test_two_rounds_and_composed_original_ids(self):
        p, t, r = fixture()
        x = np.vstack((p, p+[3., 0., 0.]))
        c, labels = np.vstack((t, t+6)), np.r_[r, r]
        baseline = analyze(x, c, labels)
        tags = np.arange(101, 101+len(baseline.faces))
        original = tuple(a.copy() for a in (x, c, labels, tags))
        a = coarsen_edges(x, c, labels, max_edge_length=.03, tags=tags)
        self.assertEqual(a.report["accepted_operations"], 2)
        self.assertEqual(a.report["attempts"], 2)
        self.assertEqual(a.report["stop_reason"], "no_candidates")
        self.assertEqual({op["remove_original_node"] for op in a.report["operations"]}, {5, 11})
        self.assertEqual(len(a.cells), 8)
        np.testing.assert_array_equal(a.point_ids, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10])
        np.testing.assert_array_equal(a.cell_ids, [0, 2, 4, 6, 7, 9, 11, 13])
        np.testing.assert_array_equal(a.points, x[a.point_ids])
        self.assertAlmostEqual(a.report["after"]["mean_ratio"]["min"], .577236746, places=8)
        self.assertAlmostEqual(a.report["after"]["volume"]["sum"], baseline.volumes.sum(), places=13)
        b = coarsen_edges(x, c, labels, max_edge_length=.03, tags=tags)
        self.assertEqual(a.report, b.report)
        np.testing.assert_array_equal(a.cells, b.cells)
        np.testing.assert_array_equal(a.tags, b.tags)
        for before, after in zip(original, (x, c, labels, tags)):
            np.testing.assert_array_equal(before, after)
        self.assertFalse(a.report["field_transfer_verified"])

    def test_operation_budget(self):
        p, t, r = fixture()
        out = coarsen_edges(p, t, r, max_edge_length=.03, max_operations=1)
        self.assertEqual(out.report["stop_reason"], "operation_budget")
        self.assertEqual(len(out.cells), 4)

    def test_noop_length_or_protection(self):
        p, t, r = fixture()
        for kw in ({"max_edge_length": .001}, {"max_edge_length": .03, "protected_nodes": [5]}):
            out = coarsen_edges(p, t, r, **kw)
            self.assertEqual(out.report["stop_reason"], "no_candidates")
            self.assertEqual(out.report["attempts"], 0)
            np.testing.assert_array_equal(out.points, p)
            np.testing.assert_array_equal(out.cells, t)

    def test_attempt_limit_and_rejection(self):
        p, t, r = fixture()
        with patch("eonmesh.edge_coarsening.contract_edge", side_effect=ContractionRejected("test gate")):
            out = coarsen_edges(p, t, r, max_edge_length=.03, max_attempts=1)
            self.assertEqual(out.report["stop_reason"], "attempt_budget")
            self.assertEqual(out.report["rejected"], {"test gate": 1})
            out = coarsen_edges(p, t, r, max_edge_length=.03, max_attempts=5)
            self.assertEqual(out.report["stop_reason"], "no_admissible_edge")
            self.assertEqual(out.report["attempts"], 2)
            np.testing.assert_array_equal(out.cells, t)

    def test_invalid_controls_and_tags(self):
        p, t, r = fixture()
        for kw in ({"max_edge_length": 0}, {"max_edge_length": .03, "max_attempts": True},
                   {"max_edge_length": .03, "protected_nodes": [5, 5]},
                   {"max_edge_length": .03, "tags": [3]},
                   {"max_edge_length": .03, "min_quality": .9}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                coarsen_edges(p, t, r, **kw)


if __name__ == "__main__":
    unittest.main()
