"""Analytic volume, aperture and rejection checks for mixed vessel sweeps."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eonmesh.mixed_transition import audit_transition
from eonmesh.transition_msh import write_transition_msh
from eonmesh.vessel_transition import vessel_transition


class VesselTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(8)*np.pi/4
        self.sections = .001*np.array([
            np.column_stack((r*np.cos(t)+.1*k, .8*r*np.sin(t), np.full(8,k)))
            for k,r in enumerate([1.,1.4,1.])])

    def test_shifted_ellipse_quality_and_volume(self):
        mesh, report = vessel_transition(self.sections, wall_fraction=.2)
        self.assertEqual(report["upper_apex"], [1,0])
        for scores, choice in zip(report["core_mean_ratio_candidates"], report["upper_apex"]):
            self.assertEqual(scores[choice], max(scores))
        np.testing.assert_array_equal(mesh["points"].reshape(3,25,3)[:,9:17], self.sections)
        self.assertEqual(len(mesh["pyramids"]), 16)
        v = audit_transition(**{k:mesh[k] for k in ("points","tets","wedges","pyramids")})
        volume = 4*np.sin(np.pi/4)*.8*2*(1+1.4+1.4**2)/3
        for region, factor in ((10,1.),(20,.44)):
            actual = v["volumes"][mesh["regions"] == region].sum()
            self.assertAlmostEqual(actual*1e9, volume*factor)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"out"
            self.assertEqual(write_transition_msh(out, **mesh), {"fluid.msh":144,"solid.msh":96})
            mapping = json.loads((out/"interface.json").read_text())
            self.assertEqual(len(mapping["nodes"]), 24)
            self.assertEqual(len(mapping["mixed_triangles"]), 32)

    def test_fluid_only(self):
        mesh, _ = vessel_transition(self.sections)
        self.assertEqual({tag for _,tag in mesh["boundary"]}, {1,2,3})
        self.assertEqual(set(mesh["regions"]), {10})
        with TemporaryDirectory() as tmp:
            self.assertEqual(write_transition_msh(Path(tmp)/"out", **mesh), {"fluid.msh":144})

    def test_invalid_profiles(self):
        warped = self.sections.copy()
        warped[1,0,0] += .0001
        for sections in (warped, self.sections[::-1], self.sections[:,::-1],
                         self.sections[:, [0,3,6,1,4,7,2,5]], self.sections[:1]):
            with self.subTest(shape=sections.shape), self.assertRaises(ValueError):
                vessel_transition(sections)
        for options in (dict(core_fraction=1), dict(wall_fraction=-.1), dict(core_fraction=True)):
            with self.assertRaises(ValueError):
                vessel_transition(self.sections, **options)
