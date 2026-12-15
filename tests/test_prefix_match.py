"""CORE-07L: asynchronous polyline samples and explicit higher-order splits."""
from itertools import permutations
import unittest

import numpy as np

from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.prefix_match import infer_prefixes
from eonmesh.quality import analyze

if __package__:
    from .branch_case import cross_paths, duct, tree_paths
else:
    from branch_case import cross_paths, duct, tree_paths


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.args = duct(cross=True)
        self.opts = dict(radius=.003, match_tolerance=.0001, max_edges=4)

    def test_trifurcation_permutations(self):
        doc = cross_paths()
        for order in permutations(doc["paths"]):
            mesh, report = refine_from_centerlines(
                *self.args, dict(doc, paths=list(order)), **self.opts,
                prefix_tolerance=.00005, allow_multifurcation=True)
            self.assertEqual(report["outlet_tree"], (101,102,103))
            self.assertEqual(len(report["junctions"]), 1)
            split = report["junctions"][0]
            self.assertLess(np.linalg.norm(np.array(split["centerline_m"])-[0,0,.001]), .00005)
            out = analyze(mesh["points"], mesh["tets"], mesh["regions"])
            self.assertAlmostEqual(out.volumes.sum()*1e9, 72.)
            self.assertEqual({tuple(sorted(f)) for f in out.faces}, set(self.args[-1]))

    def test_independent_gates(self):
        doc = cross_paths()
        with self.assertRaises(ValueError):
            refine_from_centerlines(*self.args, doc, **self.opts, prefix_tolerance=.00005)
        with self.assertRaises(ValueError):
            refine_from_centerlines(*self.args, doc, **self.opts, allow_multifurcation=True)
        for path in doc["paths"]:
            del path["points"][1]
            del path["radii_mm"][1]
        _, report = refine_from_centerlines(*self.args, doc, **self.opts, allow_multifurcation=True)
        self.assertEqual(report["outlet_tree"], (101,102,103))

    def test_nested_binary_sampling(self):
        doc = tree_paths()
        for i, path in enumerate(doc["paths"]):
            path["points"].insert(1,[.003*i,-4+i,1])
            path["radii_mm"].insert(1,1.)
        _, report = refine_from_centerlines(*duct(tree=True), doc, **self.opts,
                                            prefix_tolerance=.00003)
        self.assertEqual(report["outlet_tree"], (101,(102,103)))

    def test_hidden_reentry_and_unresolved_end(self):
        base = np.array([[0.,0,0],[1,0,0],[2,1,0],[4,-1,0]])
        mirror = base * [1,-1,1]
        with self.assertRaisesRegex(ValueError, "reconvergence"):
            infer_prefixes({101:base, 102:mirror}, .05, True)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            infer_prefixes({101:base, 102:base+[0,0,.01]}, .05, True)

    def test_unequal_length_rejoin(self):
        a = np.array([[0.,0,0],[1,0,0],[2,2,0],[3,0,0],[5,1,0]])
        b = np.array([[0.,0,0],[1,0,0],[3,0,0],[5,-1,0]])
        with self.assertRaisesRegex(ValueError, "reconvergence"):
            infer_prefixes({101:a, 102:b}, .01, True)
