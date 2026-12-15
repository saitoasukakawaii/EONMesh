"""Curved vessel frame transport, geometry gates and matched domain output."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eonmesh.curved_vessel import curved_vessel, sweep_sections
from eonmesh.transition_msh import write_transition_msh


class CurvedVesselTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(10)*2*np.pi/10
        z = np.arange(6)
        self.c = np.column_stack((.08*z*z, .2*np.sin(z), z))*.001
        self.q = np.array([np.column_stack(((1+.05*k)*np.cos(t),
                                             (.9-.04*k)*np.sin(t))) for k in z])*.001
        self.s = sweep_sections(self.c, self.q, [1,0,0])

    def test_variable_sections_and_matched_wall(self):
        mesh, quality = curved_vessel(self.s, centers=self.c, wall_fraction=.25)
        np.testing.assert_array_equal(mesh["points"].reshape(6,31,3)[:,11:21], self.s)
        self.assertAlmostEqual(quality["min_mean_ratio"],
                               min(max(pair) for pair in quality["slab_scores"]))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"vessel"
            self.assertEqual(write_transition_msh(out, **mesh), {"fluid.msh":450,"solid.msh":300})
            interface = json.loads((out/"interface.json").read_text())
            self.assertEqual(len(interface["nodes"]), 60)
            self.assertEqual(len(interface["mixed_triangles"]), 100)

    def test_frame_rigid_motion_and_profile_distance(self):
        rotation = np.array([[0,1,0],[0,0,1],[1,0,0]])
        offset = [.01,-.02,.03]
        moved = sweep_sections(self.c@rotation+offset, self.q, rotation[0])
        np.testing.assert_allclose(moved, self.s@rotation+offset, atol=1e-15)
        np.testing.assert_allclose(np.linalg.norm(self.s-self.c[:,None], axis=2),
                                   np.linalg.norm(self.q, axis=2))

    def test_straight_two_station_volume(self):
        c = np.array([[0.,0.,0.],[0.,0.,.003]])
        s = sweep_sections(c, self.q[[0,0]], [1,0,0])
        mesh, _ = curved_vessel(s)
        self.assertEqual({tag for _,tag in mesh["boundary"]}, {1,2,3})
        x = mesh["points"][mesh["tets"]]
        v = np.linalg.det(x[:,1:]-x[:,:1])/6
        self.assertTrue(np.all(v > 0))
        self.assertAlmostEqual(v.sum()*1e9, 5*.9*np.sin(np.pi/5)*3)

    def test_angular_order_recovers_abrupt_profile_change(self):
        t = np.arange(7)*2*np.pi/7
        z = np.arange(5)
        c = np.column_stack((.022*z*z, .1*np.sin(z), z))*.001
        rx = [1.157,.804,1.076,.875,1.143]
        ry = [.753,.830,.893,.930,.734]
        q = .001*np.array([np.column_stack((x*np.cos(t), y*np.sin(t)))
                           for x,y in zip(rx, ry)])
        s = sweep_sections(c, q, [1,0,0])
        _, report = curved_vessel(s, centers=c, core_fraction=.627, wall_fraction=.221)
        scores = report["slab_scores"][-1]
        self.assertEqual(scores[:2], [0.,0.])
        self.assertGreater(max(scores[2:]), 0.)

    def test_reject_frame_degeneracy(self):
        for c, axis in ((self.c[[0,0,2]], [1,0,0]), (self.c[[0,1,0]], [1,0,0]),
                        (self.c[:3], self.c[1]-self.c[0])):
            with self.assertRaises(ValueError):
                sweep_sections(c, self.q[:3], axis)

    def test_reject_fold_warp_and_twist(self):
        warped = self.s.copy()
        warped[1,0,2] += .0001
        twisted = self.s.copy()
        twisted[2] = np.roll(twisted[2], 5, axis=0)
        for s in (warped, twisted, self.s[[0,2,1]], self.s[:,::-1]):
            with self.assertRaises(ValueError):
                curved_vessel(s)
        with self.assertRaises(ValueError):
            curved_vessel(self.s, min_mean_ratio=.99)
