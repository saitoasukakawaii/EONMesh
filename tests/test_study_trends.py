"""Directional trend fits on unequal mesh spacings and replayable offline views."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh import mesh_study, study_trends
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.schema import load_json

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "directional-study.json"


class TrendTests(unittest.TestCase):
    def test_prescribed_orders_and_units(self):
        for p in (0.3, 0.5, 1, 2, 3.2, 7.5):
            for h in ([2.5, 1.75, 0.5], [1.5, 1, 0.85], [4, 2, 1]):
                y = [5 - 3 * x**p for x in h]
                for scale in (1e-8, -1, 1e6):
                    row = study_trends.fit(np.array(h) * 0.001, np.array(y) * scale)
                    self.assertAlmostEqual(row["order"], p, places=9)
                    self.assertAlmostEqual(row["extrapolated"] / scale, 5, places=9)
                    self.assertAlmostEqual(row["fine_correction"] / scale, 5 - y[2], places=9)

    def test_reversal_and_ill_conditioned_windows(self):
        for values, status in [
            ([0, 0, 0], "constant"),
            ([5, 1, 1], "plateau"),
            ([0, 1, 0.5], "reversal"),
            ([0, 1, 2], "no_positive_order"),
            ([1, 2, 5], "no_positive_order"),
        ]:
            self.assertEqual(study_trends.fit([4, 2, 1], values), dict(status=status))
        self.assertEqual(
            study_trends.fit([1.1, 1 + 1e-12, 1], [2, 1, 0])["status"], "unresolved_spacing"
        )
        for h, y in (([1, 1, 0.5], [2, 1, 0]), ([4, 2, 0], [4, 2, 1]), ([4, 2, 1], [0, 1, np.nan])):
            with self.assertRaises(ValueError):
                study_trends.fit(h, y)

    def test_apparent_tolerance_does_not_suppress_reversal_or_low_quality(self):
        spec = load_json(SAMPLE)
        levels = spec["families"]["normal"]
        for level, value in zip(levels, [0.16, 0.16001, 0.16]):
            level["qoi"]["OSI"] = value
        spec["min_quality"] = 0.8
        rows = study_trends.analyze(mesh_study.compare(spec))["families"]["normal"]
        self.assertFalse(rows["observed_passed"])
        self.assertTrue(rows["below_quality_floor"])
        osi = rows["quantities"]["OSI"]
        self.assertEqual(osi["reversals"], 1)
        self.assertTrue(osi["last_pair_within_limit"])
        self.assertNotIn("correction_within_limit", osi)
        self.assertNotIn("extrapolated", osi["windows"][-1])

    def test_no_remote_assets_and_recompute_after_receipt_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = load_json(SAMPLE)
            name = '<script>alert("bad")</script>'
            spec["tolerances"][name] = spec["tolerances"].pop("OSI")
            for level in spec["families"]["normal"]:
                level["qoi"][name] = level["qoi"].pop("OSI")
            src = root / "input.json"
            _write_json(src, spec)
            dest = root / "report"
            result = study_trends.export(src, dest)
            self.assertEqual(result, study_trends.verify(src, dest))
            view = dest / "index.html"
            text = view.read_text()
            self.assertNotIn("<script", text)
            self.assertNotIn("https://", text)
            self.assertIn("&lt;script&gt;", text)
            self.assertIn("<svg", text)
            self.assertIn("<details open", text)
            view.write_text(text + " ")
            _write_json(dest / "trends.json", dict(result, view_sha256=_hash(view)))
            with self.assertRaisesRegex(ValueError, "view differs"):
                study_trends.verify(src, dest)
            view.write_text(text)
            _write_json(
                dest / "trends.json", dict(result, observed_passed=not result["observed_passed"])
            )
            with self.assertRaisesRegex(ValueError, "report differs"):
                study_trends.verify(src, dest)
