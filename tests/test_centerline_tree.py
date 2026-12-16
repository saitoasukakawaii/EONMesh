"""Exact shared-prefix inference and independent matching to physical caps."""
from importlib.util import find_spec
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.bifurcation import refine_junction

if __package__:
    from .branch_case import duct, tree_paths
else:
    from branch_case import duct, tree_paths


def tagged():
    points, edges, tags = [], [], []
    for path, tag in zip(tree_paths()["paths"], (103,101,102)):
        start = len(points)
        points.extend(path["points"])
        for i in range(start, len(points)-1):
            edges.append([i,i+1])
            tags.append(tag)
    return SimpleNamespace(points=np.array(points)*.001, edges=np.array(edges),
                           outlet=np.array(tags))


class CenterlineTreeTests(unittest.TestCase):
    def setUp(self):
        self.args = duct(tree=True)
        self.options = dict(radius=.003, match_tolerance=.0001, max_edges=4)

    def run_case(self, lines):
        return refine_from_centerlines(*self.args, lines, **self.options)

    def test_permutations_match_explicit_refinement(self):
        expected, _ = refine_junction(*self.args, radius=.003, max_edges=4,
                                      outlet_tree=(101,(102,103)))
        for paths in permutations(tree_paths()["paths"]):
            doc = tree_paths()
            doc["paths"] = list(paths)
            mesh, report = self.run_case(doc)
            self.assertEqual(report["outlet_tree"], (101,(102,103)))
            self.assertEqual(len(report["junctions"]), 2)
            for item in report["junctions"]:
                self.assertLess(item["offset_m"], .0015)
            for k in ("tets","points","regions"):
                np.testing.assert_array_equal(mesh[k], expected[k])

    def test_tag_two_and_inconsistent_label(self):
        p,t,r,b = self.args
        self.args = p,t,r,{f:2 if tag == 101 else tag for f,tag in b.items()}
        lines = tagged()
        with self.assertRaisesRegex(ValueError, "tag disagrees"):
            self.run_case(lines)
        lines.outlet[lines.outlet == 101] = 2
        _, report = self.run_case(lines)
        self.assertEqual(report["outlet_tree"], (2,(102,103)))

    @unittest.skipUnless(find_spec("meshio"), "needs meshio")
    def test_native_lines_file(self):
        from eonmesh.centerline import Lines, read
        data = tagged()
        radii = np.full(len(data.points), .001)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"centerline.vtu"
            Lines(data.points, data.edges, data.outlet, radii, radii/2).write(path)
            _, report = self.run_case(read(path))
            self.assertEqual([v["outlet"] for v in report["path_matches"]], [103,101,102])

    def test_invalid_geometry_and_topology(self):
        for case in ("rejoin","repeat","trifurcation","offset","missing","duplicate","radius","units"):
            doc = tree_paths()
            paths = doc["paths"]
            first = paths[0]["points"]
            if case == "rejoin":
                first[1] = [1,0,1]
            elif case == "repeat":
                first[1] = first[0]
            elif case == "trifurcation":
                del first[2]
                paths[0]["radii_mm"].pop()
            elif case == "offset":
                first[2] = paths[2]["points"][2] = [6,0,10]
            elif case == "missing":
                paths.pop()
            elif case == "duplicate":
                paths[1] = paths[0]
            elif case == "radius":
                paths[0]["radii_mm"][0] = 0
            else:
                doc["units"] = "m"
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.run_case(doc)

    def test_reject_ambiguous_and_discontinuous(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            refine_from_centerlines(*self.args, tree_paths(), radius=.003, match_tolerance=.1)
        lines = tagged()
        lines.edges[1,0] = 0
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            self.run_case(lines)
