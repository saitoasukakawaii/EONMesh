"""Global fluid-star coverage, two-sided radius dips and quality fallback."""
from itertools import combinations
import json
import unittest

import numpy as np

from eonmesh.centerline_sizing import _narrowings
from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.quality import analyze

if __package__:
    from .branch_case import narrowed_tree
else:
    from branch_case import narrowed_tree


class LumenAdaptationTests(unittest.TestCase):
    def run_case(self, *, quality=.01, scope="lumen", steps=1, data=None, factor=.5):
        mesh, doc = narrowed_tree() if data is None else data
        return refine_from_centerlines(
            *mesh, doc, radius=.002, match_tolerance=.0001, radius_tolerance=0.,
            max_edges=4, min_quality=quality, adaptation=dict(max_passes=steps, scope=scope),
            sizing=dict(min_size=.0001, max_size=.002, samples_per_diameter=4,
                        narrowing=dict(window=.004, min_drop=.3, factor=factor)))

    def test_remote_constriction(self):
        mesh, report = self.run_case()
        json.dumps(report, allow_nan=False)
        event, = report["sizing"]["narrowings"]
        self.assertEqual((event["outlet"],event["peak"],event["relative_drop"]), (103,3,.5))
        self.assertAlmostEqual(event["arc_m"], .0145)
        self.assertEqual(report["marked_cells"], 576)
        self.assertEqual(report["lumen"]["split_count"], 4)
        self.assertNotIn("junction_index", report["splits"][0])
        first = report["splits"][0]
        np.testing.assert_allclose(mesh["points"][first["midpoint"]], [.0095,0,.001])
        self.assertAlmostEqual(first["target_size_m"], .0001)
        _, baseline = self.run_case(factor=1.)
        self.assertGreater(baseline["splits"][0]["target_size_m"], first["target_size_m"])
        _, local = self.run_case(scope="junctions")
        self.assertNotIn(first["edge"], [s["edge"] for s in local["splits"]])

    def test_global_residual_and_protected_surface(self):
        mesh, report = self.run_case(steps=3)
        self.assertEqual(len(report["splits"]), 12)
        edges = {e for cell in mesh["tets"] for e in combinations(sorted(cell), 2)}
        for face, _ in mesh["boundary"]:
            edges.difference_update(combinations(sorted(face), 2))
        self.assertEqual(report["adaptation"]["final"]["eligible_edges"], len(edges))
        result = analyze(mesh["points"], mesh["tets"], mesh["regions"])
        self.assertAlmostEqual(result.volumes.sum()*1e9, 92.8)
        self.assertEqual({tuple(sorted(f)) for f in result.faces}, set(narrowed_tree()[0][-1]))

    def test_quality_rejections_leave_alternatives(self):
        mesh, report = self.run_case(quality=.55)
        self.assertGreater(report["adaptation"]["passes"][0]["quality_skips"], 0)
        self.assertEqual(len(report["splits"]), 4)
        self.assertGreaterEqual(report["lumen"]["final_min_mean_ratio"], .55)
        for s in report["splits"]:
            self.assertAlmostEqual(mesh["points"][s["midpoint"],0], .0095)

    def test_solid_is_excluded(self):
        (p,t,r,boundary), doc = narrowed_tree()
        face = next(f for f,tag in boundary.items() if tag == 3 and np.all(p[list(f),2] == .002))
        del boundary[face]
        tip = p[list(face)].mean(axis=0) + [0,0,.001]
        a,b,c = face
        if np.cross(p[b]-p[a], p[c]-p[a])[2] < 0:
            b,c = c,b
        solid = [a,b,c,len(p)]
        for u,v in combinations(face,2):
            boundary[(u,v,len(p))] = 14
        args = (np.vstack([p,tip]), np.vstack([t,solid]), np.r_[r,20], boundary)
        mesh, report = self.run_case(data=(args,doc), steps=2)
        self.assertEqual(report["marked_cells"], len(t))
        np.testing.assert_array_equal(mesh["tets"][mesh["regions"] == 20], [solid])
        result = analyze(mesh["points"], mesh["tets"], mesh["regions"])
        self.assertEqual([tuple(sorted(f)) for f in result.faces[result.neighbors >= 0]], [face])

    def test_plateau_taper_and_window(self):
        for values, window, expected in [([4,2,2,4],3,1), ([4,3,2,1],3,0),
                                         ([4,2,2,4],1,0), ([2,4,4,2],3,0)]:
            _, events = _narrowings(101, np.ones(3), np.array(values,float), (window,.3,.5))
            self.assertEqual(len(events), expected)
            if events:
                self.assertEqual((events[0]["first"], events[0]["last"]), (1,2))

    def test_invalid_controls(self):
        for opts in (dict(scope="all"), dict(factor=1.5), dict(factor=True)):
            with self.assertRaises(ValueError):
                self.run_case(**opts)
