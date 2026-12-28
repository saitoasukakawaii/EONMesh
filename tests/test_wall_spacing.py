import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.bundle import build, check
from eonmesh.wall_spacing import audit, settings


def stack(steps, width=4):
    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])[:width]
    layers = [base]
    for step in steps:
        layers.append(layers[-1] - step)
    wall = np.arange(width)[None, :]
    cells = np.array(
        [np.r_[row + width, row] for row in (wall[0] + i * width for i in range(len(steps)))]
    )
    return np.vstack(layers), wall, cells[::-1]


class WallSpacingTests(unittest.TestCase):
    def test_flip_coplanar_only_and_patch_lock(self):
        from eonmesh.surface_size import _flip

        x = np.array([[0.0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 0.2, 0]])
        f = np.array([[0, 1, 2], [2, 3, 0]])
        size = np.full(4, 5.0)
        tags = np.array([3, 3])
        report = {}
        new = _flip(x, f, tags, size, 2, 0.5, report=report)
        self.assertEqual(report["coplanar_flips"]["accepted"], 1)
        self.assertEqual(set(new[0]) & set(new[1]), {1, 3})
        np.testing.assert_array_equal(_flip(x, f, [1, 3], size, 2, 0.5), f)
        np.testing.assert_array_equal(_flip(x, f, tags, size * 0.1, 2, 0.5), f)
        x[2, 2] = 0.01
        np.testing.assert_array_equal(_flip(x, f, tags, size, 2, 0.5), f)

    def test_design_shear_and_compression(self):
        for n in (3, 4):
            for dx, h, expected in [(0, 0.1, 0), (0.1, 0.1, 45), (0, 0.05, 0)]:
                mesh = stack([[dx, 0, h]], n)
                r, data = audit(*mesh, 1, 0.1, 1, {})
                self.assertAlmostEqual(r["normal_thickness_mm"]["min"], h)
                self.assertAlmostEqual(data["MaxColumnAngle_deg"][0], expected)
                self.assertAlmostEqual(data["MinFirstHeightFraction"][0], h / 0.1)
                if dx or h < 0.1:
                    with self.assertRaisesRegex(ValueError, "coverage"):
                        audit(*mesh, 1, 0.1, 1, {"min_first_fraction": 0.9, "max_angle_deg": 30})

    def test_permuted_stack_and_broken_faces(self):
        x, face, cells = stack([[0, 0, 0.1 * 1.2**i] for i in range(5)])
        r, _ = audit(x, face, cells, 5, 0.1, 1.2, {"max_growth_error": 1.0e-9})
        self.assertAlmostEqual(r["normal_thickness_mm"]["median"], 0.74416)
        with self.assertRaises(ValueError):
            audit(x, face, cells, 5, 0.1, 1.2, {}, levels=np.arange(1, 6))
        with self.assertRaises(ValueError):
            audit(x, face[:, ::-1], cells, 5, 0.1, 1.2, {})
        with self.assertRaises(ValueError):
            settings({"min_coverage": 1.01})

    @unittest.skipUnless(find_spec("igl"), "requires igl")
    def test_gap_and_port_occlusion(self):
        from eonmesh.surface_size import targets

        x, wall, _ = stack([[0, 0, 0.2]])
        # Closed box. Both opposing wall interiors, no rim curvature term.
        f = np.array(
            [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
            + [
                tri
                for i in range(4)
                for j in [(i + 1) % 4]
                for tri in [[i, i + 4, j], [j, i + 4, j + 4]]
            ]
        )
        tags = np.array([3] * 4 + [1] * 8)
        cfg = {
            "min_size": 0.01,
            "max_size": 1,
            "angle_deg": 90,
            "proximity": {"samples_per_gap": 4},
        }
        np.testing.assert_allclose(targets(x, f, tags, cfg), 0.05)
        tags[2:4] = 2
        self.assertTrue(np.all(targets(x, f, tags, cfg) > 0.05))

    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"), "requires surface extras")
    def test_fsi_bundle_and_rejected_candidate(self):
        recipe = Path(__file__).resolve().parents[1] / "examples" / "resolution-fsi.json"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mesh"
            self.assertEqual(build(recipe, out), check(out))
            import meshio

            with np.load(out / "fluid_prisms.npz", allow_pickle=False) as data:
                pinned = np.unique(data["wedges"])
            before = meshio.read(out / "repair_before.vtu").points
            after = meshio.read(out / "volume.vtu").points
            np.testing.assert_array_equal(before[pinned], after[pinned])
            self.assertTrue(np.any(before != after))
            report = json.loads((out / "prisms.json").read_text())["wall_spacing"]
            self.assertGreaterEqual(report["face_coverage"], 0.95)
            cfg = json.loads(recipe.read_text())
            cfg["geometry"]["path"] = str(recipe.parent / "lumen.obj")
            cfg["geometry"]["boundary_layer"]["wall_spacing"]["min_first_fraction"] = 2
            spec = Path(tmp) / "bad.json"
            spec.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "coverage"):
                build(spec, out.parent / "bad")
            self.assertFalse((out.parent / "bad").exists())
