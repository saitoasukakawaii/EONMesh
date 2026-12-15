"""Analytic cylinder projection, material balance and prism shape checks."""
import json
import unittest

import numpy as np

from eonmesh.curved_vessel import curved_vessel
from eonmesh.vessel_transition import optimize_vessel_transition
from eonmesh.wall_refinement import cylinder_projector, refine_wall

if __package__:
    from .wall_case import cylinder_rings
else:
    from wall_case import cylinder_rings


class ProjectionTests(unittest.TestCase):
    def case(self, wall=.3, **options):
        m,_ = curved_vessel(cylinder_rings(), wall_fraction=wall)
        defaults = dict(project=cylinder_projector([0,0,0],[0,0,2],.002),
                        max_displacement=.00012)
        defaults.update(options)
        return refine_wall(m["points"], m["tets"], m["regions"], m["boundary"],
                           target_size=.0013, max_edges=8, **defaults)

    def test_cylinder_material_balance(self):
        # Each projected diagonal raises a rectangular facet into a pyramid.
        chord = 4*np.sin(np.pi/12)
        rise = 2*(1-np.cos(np.pi/12))
        gain = 8*chord*rise/3
        for wall in (0.,.3):
            mesh, report = self.case(wall)
            json.dumps(report, allow_nan=False)
            self.assertEqual(len(report["splits"]), 8)
            pts = mesh["points"][-8:]*1000
            np.testing.assert_allclose(np.linalg.norm(pts[:,:2],axis=1), 2.)
            self.assertAlmostEqual(report["swept_volume_m3"]*1e9, gain)
            self.assertGreater(report["area_change_m2"], 0)
            for tag,expected in [(10,48+gain)] + ([(20,33.12-gain)] if wall else []):
                a,b,c,d = mesh["points"][mesh["tets"][mesh["regions"] == tag].T]
                volumes = np.linalg.det(np.stack([b-a,c-a,d-a], axis=1))/6
                self.assertTrue((volumes > 0).all())
                self.assertAlmostEqual(volumes.sum()*1e9, expected)
            if wall:
                self.assertEqual(report["after"]["interface_nodes"], 68)
                self.assertEqual(len(mesh["points"]), 193)

    def test_displacement_and_actual_height(self):
        _, report = self.case(max_displacement=.00001)
        self.assertEqual(report["splits"], [])
        self.assertGreater(report["skipped"]["projection"], 0)
        self.assertFalse(report["converged"])
        _, report = self.case(min_height=.00055)
        self.assertGreater(report["skipped"]["projection"], 0)
        self.assertGreaterEqual(report["after"]["min_height_m"], .00055)
        _, report = self.case(project=lambda x:x)
        self.assertEqual(report["swept_volume_m3"], 0.)

    def test_tilted_cylinder(self):
        axis = np.array([1.,1.,0.])
        project = cylinder_projector([1.,2.,3.], axis, 2.)
        np.testing.assert_allclose(project(np.array([3.,4.,7.])), [3,4,5])
        with self.assertRaises(ValueError):
            project(np.array([3.,4.,3.]))
        with self.assertRaises(ValueError):
            cylinder_projector([0,0,0], [0,0,0], 1.)

    def test_invalid_projection(self):
        for options in [dict(project=lambda x:np.array([np.nan,0.,0.])),
                        dict(project=lambda x:[1.,2.]), dict(project=None),
                        dict(max_displacement=None), dict(max_displacement=True)]:
            with self.assertRaises(ValueError):
                self.case(**options)

    def test_prism_choice_and_scale(self):
        scores = []
        for scale in (1.,10.):
            rings = cylinder_rings()*scale
            mesh, report = optimize_vessel_transition(
                rings, core_fractions=[.45,.55,.65,.7,.8,.9], wall_fraction=.3)
            self.assertEqual(report["core_fraction"], .65)
            score = report["min_fluid_wedge_quality"]
            scores.append(score)
            self.assertGreater(score, report["trials"][3]["min_fluid_wedge_quality"])
            np.testing.assert_array_equal(mesh["points"].reshape(5,37,3)[:,13:25], rings)
            # Straight prisms have constant Jacobian. Use determinants and
            # all pairwise distances independently of the production metric.
            start = len(mesh["tets"])
            w = np.array(mesh["wedges"])
            xyz = mesh["points"][w[mesh["regions"][start:start+len(w)] == 10]]
            det = np.linalg.det(xyz[:,1:4]-xyz[:,0:1])
            span = np.linalg.norm(xyz[:,:,None]-xyz[:,None,:], axis=-1).max(axis=(1,2))
            self.assertAlmostEqual(score, np.min(det/span**3))
        self.assertAlmostEqual(*scores)

    def test_invalid_or_infeasible_trials(self):
        for values in ([], [.7,.7], [True], [1.]):
            with self.assertRaises(ValueError):
                optimize_vessel_transition(cylinder_rings(), core_fractions=values)
        with self.assertRaisesRegex(ValueError, "no admissible"):
            optimize_vessel_transition(cylinder_rings(), core_fractions=[.7], min_tet_ratio=.99)
