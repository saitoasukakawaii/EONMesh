"""CORE-03C: complete simplicial links, endpoint collapse and rejection gates."""
import unittest

import numpy as np

from eonmesh.edge_contraction import ContractionRejected, audit_link, contract_edge
from eonmesh.quality import analyze


def fixture():
    # Split one interior edge of a tetrahedral star at 2% of its length.
    # Both vertices 4 and 5 are strictly interior to the outer tetrahedron.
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
    return p, np.asarray(fine), np.full(len(fine), 10), coarse


class EdgeContractionTests(unittest.TestCase):
    def test_complete_link_condition_and_nonadjacent_pair(self):
        _, t, _, _ = fixture()
        report = audit_link(t, (4, 5))
        for key in ("edge_exists", "keep_link_sphere", "remove_link_sphere",
                    "edge_link_cycle", "link_condition"):
            self.assertTrue(report[key], key)
        self.assertEqual(report["edge_star_cells"], 3)
        self.assertFalse(audit_link(t, (0, 4))["edge_exists"])

    def test_exact_geometry_tags_and_surviving_identity(self):
        p, t, r, coarse = fixture()
        before = analyze(p, t, r)
        tags = np.arange(101, 101+len(before.faces))
        original = (p.copy(), t.copy(), r.copy(), tags.copy())
        out = contract_edge(p, t, r, (4, 5), tags=tags)
        np.testing.assert_array_equal(out.points, p[:5])
        np.testing.assert_array_equal(out.cells, coarse)
        np.testing.assert_array_equal(out.regions, np.full(4, 10))
        np.testing.assert_array_equal(out.point_ids, np.arange(5))
        np.testing.assert_array_equal(out.cell_ids, [0, 2, 4, 6])
        self.assertEqual(out.report["deleted_cells"], [1, 3, 5])
        self.assertEqual(out.report["changed_cells"], [2, 4, 6])
        after = analyze(out.points, out.cells, out.regions)
        # Original outward-oriented triangles and their physical tags.
        def tagged(a, values):
            result = {}
            for row, tag in zip(a.faces, values):
                ids = tuple(map(int, row))
                i = ids.index(min(ids))
                result[ids[i:]+ids[:i]] = int(tag)
            return result
        self.assertEqual(tagged(before, tags), tagged(after, out.tags))
        self.assertGreater(after.mean_ratio.min(), before.mean_ratio.min())
        self.assertAlmostEqual(after.mean_ratio.min(), .57723675, places=7)
        self.assertAlmostEqual(after.volumes.sum(), before.volumes.sum(), places=13)
        self.assertFalse(out.report["field_transfer_verified"])
        self.assertTrue(out.report["merged_link_sphere"])
        for a, b in zip((p, t, r, tags), original):
            np.testing.assert_array_equal(a, b)

    def test_boundary_and_caller_protection(self):
        p, t, r, _ = fixture()
        with self.assertRaisesRegex(ContractionRejected, "protected"):
            contract_edge(p, t, r, (5, 0))
        with self.assertRaisesRegex(ContractionRejected, "protected"):
            contract_edge(p, t, r, (4, 5), protected_nodes=[4])
        with self.assertRaisesRegex(ContractionRejected, "protected"):
            contract_edge(p, t, r, (4, 5), protected_nodes=[5])

    def test_material_and_quality_gates(self):
        p, t, r, _ = fixture()
        r[2] = 20
        with self.assertRaises(ContractionRejected):
            contract_edge(p, t, r, (4, 5))
        r[:] = 10
        with self.assertRaisesRegex(ContractionRejected, "quality gate"):
            contract_edge(p, t, r, (4, 5), min_quality=.9)
        with self.assertRaisesRegex(ContractionRejected, "budget"):
            contract_edge(p, t, r, (4, 5), max_star_cells=4)

    def test_vertex_only_link_intersection_is_insufficient(self):
        # Boundary of an abstract 4-simplex: links of both endpoints are
        # spheres and the edge link is a cycle. A common triangle in the
        # two vertex links is not in the edge link. This is a combinatorial
        # counterexample, not a mesh embedded in Euclidean 3-space.
        t = np.array([[0, 1, 2, 3], [0, 1, 3, 4], [0, 1, 4, 2],
                      [0, 2, 3, 4], [1, 2, 3, 4]])
        report = audit_link(t, (0, 1))
        self.assertTrue(report["keep_link_sphere"])
        self.assertTrue(report["remove_link_sphere"])
        self.assertTrue(report["edge_link_cycle"])
        self.assertFalse(report["link_condition"])

    def test_invalid_inputs(self):
        p, t, r, _ = fixture()
        for edge in ((4, 4), (-1, 5), (4, 6), (True, 5), (4, 5.0)):
            with self.subTest(edge=edge), self.assertRaises(ValueError):
                contract_edge(p, t, r, edge)
        with self.assertRaisesRegex(ValueError, "boundary tags"):
            contract_edge(p, t, r, (4, 5), tags=[3])
        with self.assertRaises(ValueError):
            audit_link(np.vstack((t, t[0])), (4, 5))


if __name__ == "__main__":
    unittest.main()
