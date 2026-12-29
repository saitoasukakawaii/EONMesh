import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.schema import load_json
from eonmesh.surface import prepare_surface
from eonmesh.surface_remesh import Reference, settings
from eonmesh.surface_size import refine

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class RemeshTests(unittest.TestCase):
    def test_settings(self):
        for x in (
            {"passes": True},
            {"flip": 1},
            {"max_normal_deg": 90},
            {"max_deviation": -1},
            {"distance_bound": {"max_patches": True}},
            {"protect": [{"center": [0, 0], "radius": 1}]},
            {"relaxation": 2},
        ):
            with self.assertRaises(ValueError):
                settings({"max_deviation": 0.1, **x})

    @unittest.skipUnless(find_spec("igl"), "requires libigl")
    def test_collapse_projection_and_fixed_seams(self):
        g = load_json(EXAMPLES / "remesh-fsi.json")["geometry"]
        cfg = g["surface_size"]
        raw = prepare_surface({"ports": g["ports"]}, EXAMPLES / "lumen.obj")
        source = (raw.points, raw.faces, raw.tags)
        ref = Reference(raw.points, raw.faces[raw.tags == 3])
        report = {}
        p, f, t, h = refine(*source, cfg, report=report)
        before = refine(*source, {k: v for k, v in cfg.items() if k != "remesh"})
        r = report["remesh"]
        self.assertGreater(r["collapsed"], 0)
        self.assertGreater(r["projected"], 0)
        self.assertGreaterEqual(r["after"]["min"], r["before"]["min"])
        self.assertLessEqual(max(r[d]["distance"] for d in ("to_input", "from_input")), 0.02)
        for name in ("to_input", "from_input"):
            info = r[name]
            self.assertLessEqual(info["distance_upper_bound"], 0.02)
            self.assertLessEqual(info["distance_upper_bound"] - info["witness"]["distance"], 0.0001)
        self.assertLess(r["from_input"]["distance"], 1e-12)
        self.assertGreater(r["from_input"]["witness"]["distance"], 0.004)
        self.assertEqual(len(before[1]) - len(f), 2 * r["collapsed"])
        np.testing.assert_array_equal(before[0][before[1][before[2] != 3]], p[f[t != 3]])
        self.assertLess(ref.query(p[np.unique(f[t == 3])])[0].max(), 1.0e-12)
        a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
        lengths = np.linalg.norm(p[a] - p[b], axis=1)
        self.assertTrue(np.all(lengths <= np.minimum(h[a], h[b]) * (1 + 1.0e-12)))
        self.assertTrue(np.all(np.abs(h[a] - h[b]) <= 0.5 * lengths + 1.0e-12))
        cfg["remesh"].update(protect=[dict(center=[0, 0, 0], radius=30)])
        with self.assertRaisesRegex(ValueError, "insufficient accepted"):
            refine(*source, cfg)

    @unittest.skipUnless(
        all(find_spec(v) for v in ("igl", "skimage", "scipy", "vtk")), "requires centerline extras"
    )
    def test_branch_flips_and_fidelity(self):
        g = load_json(EXAMPLES / "branch-remesh-fsi.json")["geometry"]
        out = prepare_surface(g, EXAMPLES / "branch.obj")
        r = out.report["remesh"]
        self.assertGreater(r["flipped"], 0)
        self.assertGreater(r["after"]["min"], r["before"]["min"])
        self.assertLessEqual(r["relative_volume_change"], 0.01)
        self.assertLessEqual(r["to_input"]["normal_angle_deg"], 25.0)
        self.assertLessEqual(r["from_input"]["normal_angle_deg"], 25.0)
        for side in ("to_input", "from_input"):
            self.assertLessEqual(r[side]["distance_upper_bound"], 0.02)
