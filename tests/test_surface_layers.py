import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.bundle import build, check
from eonmesh.config import load_json
from eonmesh.layers import fractions, thickness_spec, thickness_values

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class SurfaceLayerTests(unittest.TestCase):
    def test_layer_growth(self):
        f = fractions(3, 2)
        np.testing.assert_allclose(np.diff(f), [1/7, 2/7, 4/7])
        np.testing.assert_allclose(fractions(3), [0, 1/3, 2/3, 1])
        with self.assertRaises(ValueError):
            fractions(1000, 10)

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy")
    def test_explicit_thickness_field(self):
        spec = thickness_spec({"source": "image_derived_estimate", "points": [[0, 0, 0], [2, 0, 0]],
                               "values": [.2, .4], "max_distance": 2})
        np.testing.assert_allclose(thickness_values(spec, np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0]])),
                                   [.2, .3, .4])
        with self.assertRaisesRegex(ValueError, "coverage"):
            thickness_values(spec, np.array([[5., 0, 0]]))

    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"), "requires TetGen and CGAL")
    def test_real_fluid_wedge_and_tet4_companion(self):
        import meshio

        cfg = load_json(EXAMPLES / "surface-fsi.json")
        g = cfg["geometry"]
        g["path"] = str(EXAMPLES / "lumen.obj")
        g["boundary_layer"] = {"thickness": .15, "layers": 2, "growth": 1.2}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "recipe.json"
            path.write_text(json.dumps(cfg))
            out = root / "mesh"
            result = build(path, out)
            self.assertEqual(result, check(out))
            report = load_json(out / "prisms.json")
            self.assertEqual(report["fluid_wedges"], result["interface_faces"] * 2)
            self.assertGreater(report["min_wedge_jacobian_m3"], 0)
            mixed = meshio.read(out / "layered.vtu")
            self.assertEqual(len(mixed.get_cells_type("wedge")), report["fluid_wedges"])
            self.assertEqual(len(mixed.get_cells_type("tetra")) + 3 * report["fluid_wedges"],
                             result["tetrahedra"])
            self.assertAlmostEqual(result["regions"]["10"]["volume"]["sum"] * 1e9,
                                   5 * 4 * np.sqrt(2) * 2, places=5)
