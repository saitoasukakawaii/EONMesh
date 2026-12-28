"""Check projected OCC patches against geometry, materials and solver exports."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import cad_sweep
from eonmesh.partition import _load
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
STEP = EXAMPLES / "stepped.brep"
PAIR = EXAMPLES / "two-solids.brep"


@unittest.skipUnless(find_spec("gmsh") and find_spec("igl"), "requires eonmesh[cad,surface]")
class CadSweepTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "sweep"
        self.step = load_json(EXAMPLES / "stepped-sweep.json")
        self.pair = load_json(EXAMPLES / "cad-sweep.json")

    def test_step_terminates_only_the_outer_columns(self):
        row = cad_sweep.export(STEP, self.step, self.root)
        np.testing.assert_allclose(row["axis"], [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(row["levels"], [0, 3, 6])
        self.assertEqual(row["intervals"], [12, 12])
        self.assertEqual(sorted(row["spans"].values()), [[1, 0], [1, 1]])
        self.assertEqual(len(row["mapped_patches"]), 2)
        self.assertEqual((row["hex8"], row["wedge6"], row["tet4"]), (864, 0, 5184))
        self.assertGreater(row["min_jacobian_bound_m3"], 0)
        self.assertLess(row["max_volume_error"], 1e-10)
        self.assertLess(row["max_face_area_error"], 1e-10)
        volume = meshio.read(self.root / "mixed/volume.vtu")
        self.assertAlmostEqual(volume.cell_data["Volume_m3"][0].sum() * 1e9, 13.5)
        self.assertEqual(cad_sweep.verify(STEP, self.root)["sha256"], row["sha256"])
        receipt = self.root / "mixed/sweep.json"
        doc = load_json(receipt)
        doc["hex8"] += 1
        receipt.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            cad_sweep.verify(STEP, self.root)

    def test_material_interface_and_port_tags_survive_triangulation(self):
        row = cad_sweep.export(PAIR, self.pair, self.root)
        skin = meshio.read(self.root / "mixed/boundaries.vtu")
        ids = np.concatenate(skin.cell_data["BoundaryID"])
        inner = np.concatenate(skin.cell_data["NeighborID"]) >= 0
        np.testing.assert_array_equal(inner, ids == 3)
        _, t, region, audit, tags, _ = _load(self.root / "mesh")
        self.assertEqual(set(region), {10, 20})
        self.assertEqual(set(tags), {1, 2, 3, 11, 12, 14})
        self.assertEqual(set(ids), set(tags))
        self.assertEqual(len(t), 6 * row["hex8"] + 3 * row["wedge6"])
        self.assertGreater(inner.sum(), 0)
        self.assertEqual(row["interface_triangles"], 2 * inner.sum())
        self.assertEqual((audit.neighbors >= 0).sum(), row["interface_triangles"])
        self.assertLessEqual(row["max_sampled_chord"], self.pair["max_chord"])
        cad_sweep.verify(PAIR, self.root)

    def test_triangles_without_companion(self):
        options = dict(self.step, style="triangles", tet_companion=False)
        row = cad_sweep.export(STEP, options, self.root)
        self.assertEqual(row["hex8"], 0)
        self.assertGreater(row["wedge6"], 0)
        self.assertNotIn("tet4", row)
        self.assertEqual(set(self.root.iterdir()), {self.root / "mixed"})
        cad_sweep.verify(STEP, self.root)

    def test_failed_controls_do_not_publish(self):
        for source, options, message in (
            (STEP, dict(self.step, axis=[1, 1, 0]), "axis"),
            (STEP, dict(self.step, max_cells=1), "budget|max_cells"),
            (PAIR, dict(self.pair, max_chord=1e-6), "chord"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                cad_sweep.export(source, options, self.root)
            self.assertFalse(self.root.exists())
