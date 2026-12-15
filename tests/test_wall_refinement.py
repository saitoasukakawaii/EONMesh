"""Independent checks on both sides of a conforming wall."""
from itertools import combinations
import json
import unittest

import numpy as np

from eonmesh.quality import analyze
from eonmesh.wall_refinement import refine_wall

if __package__:
    from .branch_case import duct
    from .wall_case import square_tube
else:
    from branch_case import duct
    from wall_case import square_tube


def skin(tets):
    faces = set()
    for cell in tets:
        faces.symmetric_difference_update(combinations(sorted(cell), 3))
    return faces


class WallTests(unittest.TestCase):
    def test_shared_nodes_and_volumes(self):
        args = square_tube()
        mesh, report = refine_wall(*args, target_size=.0012, max_edges=8, min_height=.0009)
        json.dumps(report, allow_nan=False)
        p,t,r = (mesh[k] for k in ("points","tets","regions"))
        wall = skin(t[r == 10]) & skin(t[r == 20])
        self.assertEqual(len(wall), 80)
        shared = {v for face in wall for v in face}
        self.assertEqual(len(shared), 48)
        self.assertEqual(set(t[r == 10].flat) & set(t[r == 20].flat), shared)
        self.assertEqual(dict(mesh["boundary"]), args[-1])
        for s in report["splits"]:
            self.assertIn(s["midpoint"], shared)
            np.testing.assert_array_equal(p[s["midpoint"]], p[s["edge"]].mean(axis=0))
            self.assertEqual(set(args[2][s["cells"]]), {10,20})
        for tag,expected in [(10,16.), (20,48.)]:
            a,b,c,d = p[t[r == tag].T]
            v = np.linalg.det(np.stack([b-a,c-a,d-a],axis=1))/6
            self.assertTrue((v > 0).all())
            self.assertAlmostEqual(v.sum()*1e9, expected)
        self.assertEqual(report["final_oversized"], 24)
        self.assertFalse(report["converged"])

    def test_cfd_label_inheritance(self):
        args = duct(tree=True)
        mesh, report = refine_wall(*args, target_size=.0012, max_edges=8)
        boundary = dict(mesh["boundary"])
        self.assertEqual(set(boundary), skin(mesh["tets"]))
        for tags in (args[-1], boundary):
            self.assertEqual(sum(tag != 3 for tag in tags.values()), 32)
        self.assertTrue(all(boundary[f] == tag for f,tag in args[-1].items() if tag != 3))
        self.assertEqual(report["after"]["wall_faces"], 368+16)
        self.assertAlmostEqual(report["after"]["area_m2"]*1e6, 184.)
        self.assertEqual(report["after"]["interface_nodes"], 0)

    def test_neighbor_heights(self):
        for args in (duct(tree=True), square_tube()):
            mesh, report = refine_wall(*args, target_size=.0012, min_height=.0009, max_edges=500)
            self.assertGreater(report["skipped"]["height"], 0)
            p,t,r = (mesh[k] for k in ("points","tets","regions"))
            a = analyze(p,t,r)
            tags = dict(mesh["boundary"])
            for face,i,j in zip(a.faces,a.owners,a.neighbors):
                if j < 0 and tags[tuple(sorted(face))] != 3:
                    continue
                x,y,z = p[face]
                normal = np.cross(y-x,z-x)
                for cell in (i,j):
                    if cell >= 0:
                        opposite, = set(t[cell])-set(face)
                        h = abs(np.dot(p[opposite]-x,normal))/np.linalg.norm(normal)
                        self.assertGreaterEqual(h, .0009)

    def test_no_partial_splits(self):
        args = square_tube()
        for option, reason in [(dict(max_cells=387),"budget"), (dict(min_quality=.99),"quality")]:
            mesh, report = refine_wall(*args, target_size=.0012, **option)
            self.assertEqual(report["splits"], [])
            self.assertGreater(report["skipped"][reason], 0)
            self.assertFalse(report["converged"])
            np.testing.assert_array_equal(mesh["tets"], args[1])
        _, report = refine_wall(*args, target_size=.002)
        self.assertTrue(report["converged"])

    def test_repeated_pass_and_interface_identity(self):
        mesh, _ = refine_wall(*square_tube(), target_size=.0012, max_edges=8)
        second, report = refine_wall(mesh["points"], mesh["tets"], mesh["regions"],
                                     mesh["boundary"], target_size=.0012, max_edges=8)
        self.assertEqual(report["before"]["interface_nodes"], 48)
        self.assertEqual(report["after"]["interface_nodes"], 56)
        self.assertEqual(len(second["points"]), 141)

    def test_invalid_controls_and_labels(self):
        args = square_tube()
        for opt in (dict(min_height=.002), dict(max_cells=383), dict(min_quality=1.1),
                    dict(max_edges=True), dict(min_height=-1), dict(min_height=np.nan)):
            with self.assertRaises(ValueError):
                refine_wall(*args, target_size=.001, **opt)
        labels = list(args[-1].items())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            refine_wall(*args[:3], labels+labels[:1], target_size=.001)
