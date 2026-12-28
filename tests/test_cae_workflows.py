import copy
import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import mesh_study, quadratic_tet, sweep_hex
from eonmesh.bundle import build
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class StudyTests(unittest.TestCase):
    def test_oscillatory_shear_and_zero(self):
        w = np.zeros((3, 3, 3))
        w[:, 0, 0] = [1, -1, 1]
        w[:, 1, 1] = [2, 2, 2]
        values = mesh_study.shear_cycle([0, 0.1, 1], w)
        np.testing.assert_allclose(values["TAWSS_Pa"], [1, 2, 0])
        np.testing.assert_allclose(values["OSI"], [0.5, 0, np.nan])
        np.testing.assert_array_equal(values["OSI_defined"], [True, True, False])

    def test_controlled_family_and_zero_reference(self):
        spec = load_json(EXAMPLES / "directional-study.json")
        result = mesh_study.compare(spec)
        self.assertTrue(result["passed"])
        self.assertEqual(result["families"]["normal"]["first_passing_level_zero_based"], 1)
        levels = spec["families"]["normal"]
        levels[-1]["qoi"]["OSI"] = 0.0
        result = mesh_study.compare(spec)
        self.assertFalse(result["passed"])
        self.assertIsNone(
            result["families"]["normal"]["levels"][0]["differences"]["OSI"]["relative"]
        )
        json.dumps(result, allow_nan=False)
        levels[0]["spacing_mm"]["core"] *= 2
        with self.assertRaisesRegex(ValueError, "controlled"):
            mesh_study.compare(spec)
        levels[0]["spacing_mm"]["core"] /= 2
        levels[0]["case"]["time_step_s"] *= 2
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            mesh_study.compare(spec)


class QuadraticTests(unittest.TestCase):
    def test_shared_node_recovery_and_interface_lock(self):
        p = np.vstack((np.eye(4)[:, 1:], [0.25] * 3))
        t = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
        cfg = dict(edges=[[4, 0]], targets=[[0.4, 0.4, 0.4]], max_relaxation=1)
        x, c, bound, report = quadratic_tet.elevate(p, t, [10] * 4, **cfg)
        self.assertEqual(len(x), 15)
        self.assertEqual(len(np.unique(c[:, 4:])), 10)
        self.assertGreater(bound.min(), 0)
        self.assertEqual(report["initial_nonpositive"], 3)
        self.assertEqual(report["moved_midsides"], 1)
        with self.assertRaisesRegex(ValueError, "constraints"):
            quadratic_tet.elevate(p, t, [10, 20, 10, 10], **cfg)
        cfg["max_relaxation"] = 0.01
        with self.assertRaisesRegex(ValueError, "constraints"):
            quadratic_tet.elevate(p, t, [10] * 4, **cfg)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ref"
            r = build(EXAMPLES / "smooth-fsi.json", src)
            result = quadratic_tet.export(src, Path(tmp) / "result")
            self.assertEqual(result["cells"], r["tetrahedra"])
            self.assertGreater(result["min_scaled_lower_bound"], 0)


class SweepTests(unittest.TestCase):
    def test_correspondence(self):
        cfg = load_json(EXAMPLES / "sweep-hex.json")
        x, c, layer, f, tags = sweep_hex.generate(cfg)
        self.assertEqual(x.shape, (45, 3))
        self.assertEqual(c.shape, (16, 8))
        self.assertEqual(len(f), 40)
        self.assertEqual(int((tags == 3).sum()), 32)
        self.assertFalse(layer.any())
        np.testing.assert_allclose(x[4], [0, 0, 0])
        np.testing.assert_allclose(x[-5], [0.4, 0, 4])
        for key in ("bottom", "left"):
            bad = copy.deepcopy(cfg)
            bad["sections_mm"][1][key].pop()
            with self.assertRaises(ValueError):
                sweep_hex.generate(bad)

    @unittest.skipUnless(
        find_spec("igl") and find_spec("scipy") and shutil.which("g++"), "requires hex extra"
    )
    def test_roundtrip_and_inversion(self):
        from eonmesh.centerline_hex import verify

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_json(EXAMPLES / "sweep-hex.json")
            out = root / "mesh"
            report = sweep_hex.build(EXAMPLES / "sweep-hex.json", out)
            self.assertEqual(report["hex8"], verify(out)["hex8"])
            cfg["sections_mm"].reverse()
            recipe = root / "bad.json"
            recipe.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "Nonpositive"):
                sweep_hex.build(recipe, root / "bad")
            self.assertFalse((root / "bad").exists())
