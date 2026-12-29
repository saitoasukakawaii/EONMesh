import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.bundle import build, check
from eonmesh.schema import load_json
from eonmesh.surface import prepare_surface
from eonmesh.surface_wrap import settings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE = EXAMPLES / "wrapped-lumen.json"
SOURCE = EXAMPLES / "lumen-leak.obj"
SURFACE = all(find_spec(k) for k in ("scipy", "igl", "skimage"))


class WrapperTests(unittest.TestCase):
    def test_bad_settings(self):
        spec = load_json(EXAMPLE)["geometry"]["wrapper"]
        for invalid in (
            {"max_voxels": True},
            {"distance_bound": {"max_uncertainty": -1}},
            {"projection": 1.2},
            {"spacing": 0},
            {"channels": [{"points": [[0, 0, 0]], "radius": 1}]},
        ):
            with self.assertRaises(ValueError):
                settings({**spec, **invalid})

    @unittest.skipUnless(SURFACE, "requires surface and centerline extras")
    def test_leak_and_ports(self):
        g = load_json(EXAMPLE)["geometry"]
        data = prepare_surface(g, SOURCE)
        r = data.report["wrapper"]
        self.assertEqual(set(data.tags), {1, 2, 3})
        for tag, x in ((1, 0), (2, 5)):
            np.testing.assert_allclose(
                data.points[data.faces[data.tags == tag], 0], x, atol=1.0e-10
            )
        self.assertEqual(r["seal_openings"], [2])
        self.assertLess(max(rec["relative_change"] for rec in r["ports"]), 0.01)
        self.assertGreater(r["final_channels"][0]["min_radius_bound"], 1.0)
        self.assertLess(max(r["to_input"]["distance"], r["from_input"]["distance"]), 0.1)
        for name in ("to_input", "from_input"):
            info = r[name]
            self.assertLessEqual(info["distance_upper_bound"], 0.1)
            self.assertLessEqual(info["distance_upper_bound"] - info["witness"]["distance"], 0.001)

    @unittest.skipUnless(SURFACE, "requires surface and centerline extras")
    def test_refuse_channel_loss_leaks_or_bad_constraints(self):
        cases = [
            ({"seal_openings": []}, "assign each opening"),
            ({"max_gap": 0.02}, "declared leak"),
            ({"seed": [2.5, 2.75, 0]}, "leaked"),
            ({"max_deviation": 0.005}, "sampled deviation"),
            ({"distance_bound": {"max_depth": 0}}, "unresolved surface distance"),
            ({"outside": [[3, 0, 0]]}, "exterior probe"),
            (
                {"channels": [dict(points=[[1, 0, 1.9], [4, 0, 1.9]], radius=0.5)]},
                "channel clearance",
            ),
            ({"max_voxels": 600}, "voxel budget"),
        ]
        for values, reason in cases:
            g = load_json(EXAMPLE)["geometry"]
            g["wrapper"].update(values)
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, reason):
                prepare_surface(g, SOURCE)

    @unittest.skipUnless(SURFACE and find_spec("tetgen"), "requires TetGen")
    def test_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mesh"
            self.assertEqual(build(EXAMPLE, out), check(out))
            report = load_json(out / "manifest.json")["surface_stages"]["wrapper"]
            self.assertEqual(report["seal_openings"], [2])
