import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.adapt_prisms import export, settings
from eonmesh.adaptive_front import advance
from eonmesh.bundle import build, check
from eonmesh.partition import _load
from eonmesh.schema import load_json
from tests.test_branch_repair import _pinch

EXAMPLES = Path(__file__).parents[1] / "examples"


@unittest.skipUnless(all(find_spec(k) for k in ("igl", "scipy", "tetgen")), "requires surface")
class LayerAdaptTests(unittest.TestCase):
    def test_total_thickness_and_growth(self):
        g = dict(
            thickness=0.22,
            layers=4,
            growth=1.2,
            adaptive_front=dict(
                redistribute=True, local_limits=[dict(center=[0, -0.3, 4], radius=0.75, layers=2)]
            ),
        )
        layer = advance(*_pinch(), g, 0.001)
        x = layer.xyz[layer.rings]
        np.testing.assert_allclose(np.linalg.norm(x[0] - x[-1], axis=1), 0.22)
        distances = np.linalg.norm(np.diff(x, axis=0), axis=2)
        active = distances[1:] > 0
        np.testing.assert_allclose(distances[1:][active] / distances[:-1][active], 1.2)
        self.assertEqual(layer.report["design_coverage"], 1.0)
        self.assertGreater(layer.report["transition_pyramids"], 0)

    def test_directions_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            build(EXAMPLES / "resolution-fsi.json", src)
            p, t, r, a, tags, _ = _load(src)
            wall = p[a.faces[tags == 3]]
            center = wall.mean(axis=1) * 1.0e3
            flags = np.select([center[:, 0] < 1.5, center[:, 0] > 3.5], [2.0, 0.0], default=0.5)
            np.savez(root / "normal.npz", normal=flags)
            first = export(src, root / "normal.npz", {}, root / "one")
            self.assertEqual(first["input_wall_faces"], first["output_wall_faces"])
            self.assertEqual(set(first["actual_layers"]), {"2", "3", "4"})
            self.assertEqual(first["actual_layers"], first["target_layers"])
            p, t, r, a, tags, _ = _load(root / "one" / "mesh")
            updated = p[a.faces[tags == 3]]
            self.assertEqual(
                set(map(tuple, wall.reshape(-1, 3))), set(map(tuple, updated.reshape(-1, 3)))
            )
            np.savez(
                root / "tangential.npz",
                tangential=np.where(updated.mean(axis=1)[:, 1] > 0.0007, 2.0, 0.0),
            )
            second = export(root / "one" / "mesh", root / "tangential.npz", {}, root / "two")
            self.assertGreater(second["split"], 0)
            self.assertGreater(second["collapsed"], 0)
            self.assertEqual(
                second["normal_refine_requests"] + second["normal_coarsen_requests"], 0
            )
            self.assertEqual(second["design_coverage"], 1.0)
            check(root / "two" / "mesh")
            self.assertEqual(
                load_json(root / "two" / "mesh" / "prisms.json")["wall_spacing"]["face_coverage"],
                1.0,
            )
            np.savez(root / "bad.npz", normal=[2.0])
            with self.assertRaisesRegex(ValueError, "per wall"):
                export(src, root / "bad.npz", {}, root / "bad")
            self.assertFalse((root / "bad").exists())

    def test_validation(self):
        with self.assertRaises(ValueError):
            settings(dict(coarsen_below=1.1))
        with self.assertRaises(ValueError):
            advance(
                *_pinch(), dict(thickness=0.22, layers=2, adaptive_front=dict(counts=[2])), 0.001
            )
