"""CORE-07O sizing and protected edge selection."""
import json
import unittest

import numpy as np

from eonmesh.centerline_sizing import CenterlineSizing
from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.quality import analyze

if __package__:
    from .branch_case import duct, tree_paths
else:
    from branch_case import duct, tree_paths


class SizingTests(unittest.TestCase):
    def field(self, path, radii, centers=(), **options):
        cfg = dict(min_size=.01, max_size=10., samples_per_diameter=2, growth=.5)
        cfg.update(options)
        return CenterlineSizing({101:np.array(path, float)}, {101:np.array(radii, float)},
                                dict(enumerate(centers)), cfg)

    def test_taper_off_axis_and_endpoint(self):
        field = self.field([[0,0,0],[10,0,0]], [1,4])
        # slope .3 and growth .5 give a perpendicular coefficient of .4
        x = np.array([[5,0,0],[5,2,0],[-1,0,0],[12,0,0]])
        np.testing.assert_allclose(field.sample(x), [2.5,3.3,1.5,5.])
        steep = self.field([[0,0,0],[10,0,0]], [8,1])
        np.testing.assert_allclose(steep.sample(x[:1]), [3.5])

    def test_turn_and_junction_limits(self):
        path = [[-1,0,0],[0,0,0],[0,1,0]]
        field = self.field(path, [1]*3, [[0,0,0]], max_turn=np.pi/4, junction_factor=.5)
        np.testing.assert_allclose(field.sample(np.array([[0,0,0],[0,0,.2]])), [.25,.35])

    def test_continuity_and_bounds(self):
        field = self.field([[0,0,0],[1,0,0]], [.1,4], min_size=.2, max_size=.8)
        x = np.zeros((301,3))
        x[:,0] = np.linspace(-1,2,len(x))
        h = field.sample(x)
        self.assertEqual((h.min(), h.max()), (.2,.8))
        self.assertLessEqual(abs(np.diff(h)).max(), .005+1e-14)

    def run_tree(self, doc, **options):
        cfg = dict(min_size=.0002, max_size=.001, samples_per_diameter=4)
        cfg.update(options)
        return refine_from_centerlines(*duct(tree=True), doc, radius=.003, max_edges=4,
                                       match_tolerance=.0001, sizing=cfg, min_quality=.1)

    def test_protected_priority_and_determinism(self):
        mesh, report = self.run_tree(tree_paths())
        json.dumps(report, allow_nan=False)
        doc = tree_paths()
        doc["paths"].reverse()
        other, reverse = self.run_tree(doc)
        np.testing.assert_array_equal(mesh["tets"], other["tets"])
        self.assertEqual(report["splits"], reverse["splits"])
        self.assertEqual([j["split_count"] for j in report["junctions"]], [4,4])
        original, _, _, boundary = duct(tree=True)
        ratios = []
        for split in report["splits"]:
            a,b = original[split["edge"]]
            ratio = np.linalg.norm(a-b)/split["target_size_m"]
            self.assertAlmostEqual(split["length_over_target"], ratio)
            self.assertGreater(ratio, 1.)
            ratios.append(ratio)
        self.assertEqual(ratios, sorted(ratios, reverse=True))
        result = analyze(mesh["points"], mesh["tets"], mesh["regions"], min_mean_ratio=.1)
        self.assertAlmostEqual(result.volumes.sum()*1e9, 96.)
        self.assertEqual(set(boundary), {tuple(sorted(f)) for f in result.faces})

    def test_satisfied_mesh_unchanged(self):
        mesh, report = self.run_tree(tree_paths(), min_size=.005, max_size=.006)
        self.assertEqual(report["sizing"]["oversized_edges"], 0)
        self.assertEqual(report["splits"], [])
        for name, data in zip(("points","tets","regions"), duct(tree=True)):
            np.testing.assert_array_equal(mesh[name], data)

    def test_invalid_settings(self):
        for opts in (dict(growth=0), dict(max_turn=4), dict(min_size=.002),
                     dict(junction_factor=1.2), dict(samples_per_diameter=True), dict(other=1)):
            with self.assertRaises(ValueError):
                self.run_tree(tree_paths(), **opts)
