import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import profile_sweep as sweep
from eonmesh import quad_profile as profile
from eonmesh.bundle_io import _write_json
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ProfileTests(unittest.TestCase):
    def test_concave_visible_diagonals_and_paving(self):
        p = [[0, 0], [4, 0], [4, 1], [2, 1], [2, 3], [0, 3]]
        for method in ("recursive", "triangles", "pair", "subdivide"):
            x, f, boundary, layer, q, area = profile.generate(
                dict(boundary_mm=p, method=method, pave_mm=[0.1])
            )
            self.assertAlmostEqual(area.sum(), 8)
            self.assertGreater(q.min(), 0)
            self.assertEqual(len(boundary), 12 if method == "subdivide" else 6)
            if method in ("recursive", "pair", "subdivide"):
                self.assertTrue(all(len(face) == 4 for face in f))
            self.assertEqual(sum(layer > 0), 24 if method == "subdivide" else 6)
        for bad in (
            dict(boundary_mm=p[:-1], method="recursive"),
            dict(boundary_mm=p[::-1]),
            dict(boundary_mm=p, pave_mm=[1.5]),
            dict(boundary_mm=[[0, 0], [1, 2], [2, 0], [1, 1], [0, 2]]),
            dict(boundary_mm=p, min_quality=1.1),
            dict(boundary_mm=p, pave_mm=[0.7]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                profile.generate(bad)

    def test_orthogonal_rails(self):
        cfg = load_json(EXAMPLES / "thin-section.json")
        x, *_ = profile.generate(cfg["profile"])
        grid = x.reshape(6, 17, 2)
        for edge, nxt in ((0, 1), (-1, -2)):
            tangent = np.gradient(grid[edge], axis=0)
            normal = grid[nxt] - grid[edge]
            np.testing.assert_allclose(np.sum(tangent * normal, axis=1), 0, atol=1e-14)
        cfg["profile"]["strip"]["across"] = 2
        with self.assertRaisesRegex(ValueError, "strip"):
            profile.generate(cfg["profile"])

    def test_mixed_section_rotation_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "case"
            result = sweep.export(EXAMPLES / "paved-section.json", out)
            self.assertEqual(sweep.verify(out), result)
            self.assertGreater(result["wedge6"], 0)
            self.assertGreater(result["hex8"], 0)
            result["area_m2"] *= 0.99
            _write_json(out / "sweep.json", result)
            with self.assertRaisesRegex(ValueError, "receipt"):
                sweep.verify(out)

    def test_nonpositive_interior_and_analytic_volume(self):
        profile = dict(boundary_mm=[[0, 0], [1, 0], [1, 1], [0, 1]], method="recursive")
        spec = dict(stations=[dict(z_mm=0), dict(z_mm=2, rotation_deg=90)], divisions=[1])
        cfg = dict(profile=profile, sweep=spec)
        _, row, _ = sweep._mesh(cfg)
        self.assertAlmostEqual(row["volume_m3"] * 1e9, 4.0 / 3)
        self.assertAlmostEqual(row["min_jacobian_m3"] * 1e9, 1.0)
        spec["stations"][1]["rotation_deg"] = 180
        with self.assertRaisesRegex(ValueError, "rotation"):
            sweep._mesh(cfg)
        spec["stations"][1]["rotation_deg"] = 179.99999
        with self.assertRaisesRegex(ValueError, "Jacobian"):
            sweep._mesh(cfg)

    @unittest.skipUnless(find_spec("igl"), "requires libigl")
    def test_centered_skin_conserves_twisted_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "case"
            sample = EXAMPLES / "paved-section.json"
            result = sweep.export_tet(sample, out)
            self.assertEqual(sweep.verify_tet_sweep(out), result)
            self.assertLess(abs(result["relative_volume_change"]), 1e-13)
            cfg = load_json(sample)
            cfg["sweep"]["tet_sides"] = "diagonal"
            _, coarse = sweep._tetrahedra(cfg)
            self.assertGreater(abs(coarse["relative_volume_change"]), 1e-3)
