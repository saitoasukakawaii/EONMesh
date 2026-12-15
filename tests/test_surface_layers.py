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


    @unittest.skipUnless(find_spec("scipy") and find_spec("tetgen") and find_spec("igl"),
                         "requires sampled fields, TetGen and CGAL")
    def test_real_sampled_layer_thickness_and_independent_readback(self):
        from eonmesh.bundle import _hash

        cfg = load_json(EXAMPLES / "surface-fsi.json")
        g = cfg["geometry"]
        g["path"] = str(EXAMPLES / "lumen.obj")
        g["boundary_layer"] = {
            "thickness": {"source": "user_assumption",
                          "points": [[0., 0., 0.], [5., 0., 0.]],
                          "values": [.12, .15], "max_distance": 6., "neighbors": 2},
            "layers": 2, "growth": 1.2, "max_neighbor_ratio": 1.5,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            out = root / "mesh"
            self.assertEqual(build(recipe, out), check(out))
            receipt = load_json(out / "prisms.json")["prescribed_layer_thickness"]
            self.assertEqual(receipt["mode"], "sampled")
            self.assertTrue(receipt["prescribed_thickness_verified"])
            self.assertTrue(receipt["wall_identities_verified"])
            self.assertLess(receipt["min_target_recipe_units"], receipt["max_target_recipe_units"])
            self.assertLessEqual(receipt["max_neighbor_ratio"], 1.5)
            self.assertLess(receipt["column_thickness"]["max_relative_thickness_error"], 1e-7)
            # Change the recorded prescription while keeping the physical
            # mesh and its relative layer growth unchanged. Even after a
            # manifest rehash, independent absolute thickness must reject it.
            stored = out / "recipe.json"
            altered = load_json(stored)
            altered["geometry"]["boundary_layer"]["thickness"]["values"] = [.132, .165]
            stored.write_text(json.dumps(altered))
            manifest_path = out / "manifest.json"
            manifest = load_json(manifest_path)
            manifest["sha256"]["recipe.json"] = _hash(stored)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "thickness differs"):
                check(out)


    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"),
                         "requires TetGen and CGAL")
    def test_real_clearance_guard_reduction_and_readback(self):
        from eonmesh.bundle import _hash

        cfg = load_json(EXAMPLES / "surface-fsi.json")
        g = cfg["geometry"]
        g["path"] = str(EXAMPLES / "lumen.obj")
        g["boundary_layer"] = {
            "thickness": .2, "layers": 2, "growth": 1.2,
            "clearance_guard": {"fraction": .035, "min_fraction": .5},
            "max_neighbor_ratio": 1.5,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            out = root / "mesh"
            self.assertEqual(build(recipe, out), check(out))
            report = load_json(out / "prisms.json")
            receipt = report["prescribed_layer_thickness"]
            cap = receipt["clearance_guard"]
            self.assertTrue(receipt["effective_thickness_verified"])
            self.assertTrue(receipt["automatic_thickness_reduction"])
            self.assertGreater(cap["reduced_nodes"], 0)
            self.assertLess(cap["max_effective_recipe_units"], .2)
            self.assertGreaterEqual(cap["min_retained_fraction"], .5-1e-12)
            self.assertGreater(report["min_wedge_jacobian_m3"], 0.)
            # Geometry is unchanged but a different reduction policy must
            # not pass the independently reconstructed column thickness.
            stored = out / "recipe.json"
            altered = load_json(stored)
            altered["geometry"]["boundary_layer"]["clearance_guard"]["fraction"] = .04
            stored.write_text(json.dumps(altered))
            manifest_path = out / "manifest.json"
            manifest = load_json(manifest_path)
            manifest["sha256"]["recipe.json"] = _hash(stored)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "thickness differs"):
                check(out)


    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"),
                         "requires TetGen and CGAL")
    def test_real_feedback_bundle_and_source_bound_replay(self):
        from unittest.mock import patch

        cfg = load_json(EXAMPLES / "surface-fsi.json")
        g = cfg["geometry"]
        g["path"] = str(EXAMPLES / "lumen.obj")
        g["boundary_layer"] = {
            "thickness": .15, "layers": 2, "growth": 1.2,
            "feedback_guard": {"max_retries": 3, "min_fraction": .5},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            out = root / "mesh"
            result = build(recipe, out)
            # An audit may replay accepted feedback, but cannot search again
            # or call the volume mesher to reconstruct a published bundle.
            with patch("eonmesh.layer_feedback.repair_core", side_effect=AssertionError("search rerun")), \
                    patch("eonmesh.surface._tetgen", side_effect=AssertionError("mesher rerun")):
                self.assertEqual(result, check(out))
            report = load_json(out / "prisms.json")
            receipt = report["prescribed_layer_thickness"]
            self.assertTrue(receipt["effective_thickness_verified"])
            self.assertTrue(receipt["source_core_boundary_verified"])
            self.assertTrue(receipt["source_port_tags_verified"])
            self.assertEqual(receipt["feedback_guard"]["retries"], 0)
            self.assertFalse(receipt["feedback_replay"]["candidate_search_repeated"])
            self.assertGreater(report["min_wedge_jacobian_m3"], 0.)

    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"),
                         "requires TetGen and CGAL")
    def test_real_combined_feedback_and_clearance_rejects_forged_mapping(self):
        from eonmesh.bundle import _hash

        cfg = load_json(EXAMPLES / "surface-fsi.json")
        g = cfg["geometry"]
        g["path"] = str(EXAMPLES / "lumen.obj")
        g["boundary_layer"] = {
            "thickness": .2, "layers": 2, "growth": 1.2,
            "clearance_guard": {"fraction": .035, "min_fraction": .5},
            "feedback_guard": {"max_retries": 3, "min_fraction": .25},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            out = root / "mesh"
            self.assertEqual(build(recipe, out), check(out))
            receipt = load_json(out / "prisms.json")["prescribed_layer_thickness"]
            self.assertTrue(receipt["automatic_thickness_reduction"])
            self.assertEqual(receipt["feedback_guard"]["settings"]["min_fraction"], .5)
            self.assertGreater(receipt["clearance_guard"]["reduced_nodes"], 0)
            # A fresh manifest hash must not authorize forged source IDs.
            archive = out / "fluid_prisms.npz"
            with np.load(archive, allow_pickle=False) as stored:
                data = {k: stored[k] for k in stored.files}
            data["feedback_outer_ids"][[0, 1]] = data["feedback_outer_ids"][[1, 0]]
            np.savez_compressed(archive, **data)
            manifest_path = out / "manifest.json"
            manifest = load_json(manifest_path)
            manifest["sha256"][archive.name] = _hash(archive)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "feedback original wall or fixed port"):
                check(out)


    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"),
                         "requires TetGen and CGAL")
    def test_real_nonzero_feedback_and_complete_swept_shell_readback(self):
        from unittest.mock import patch
        from eonmesh.bundle import _hash

        cfg = load_json(EXAMPLES / "surface-fsi.json")
        g = cfg["geometry"]
        g["path"] = str(EXAMPLES / "lumen.obj")
        # This 2.2 mm offset exceeds the octagonal tube radius. The
        # actual source face orientation gate must reject the first
        # core, rather than accepting a fabricated backend response.
        # Ratio one propagates the reduction over this connected wall:
        # 2.2 * .07 = .154 mm, close to the validated .15 mm fixture.
        g["boundary_layer"] = {
            "thickness": 2.2, "layers": 2, "growth": 1.2,
            "max_neighbor_ratio": 1.,
            "feedback_guard": {"shrink_factor": .07, "min_fraction": .05,
                               "max_retries": 0, "swept_shell_guard": True},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            blocked = root / "blocked"
            with self.assertRaisesRegex(ValueError, "retry budget exhausted"):
                build(recipe, blocked)
            self.assertFalse(blocked.exists())
            g["boundary_layer"]["feedback_guard"]["max_retries"] = 1
            recipe.write_text(json.dumps(cfg))
            out = root / "mesh"
            result = build(recipe, out)
            with patch("eonmesh.layer_feedback.repair_core", side_effect=AssertionError("search rerun")), \
                    patch("eonmesh.surface._tetgen", side_effect=AssertionError("mesher rerun")):
                self.assertEqual(result, check(out))
            report = load_json(out / "prisms.json")
            receipt = report["prescribed_layer_thickness"]
            feedback = receipt["feedback_guard"]
            self.assertEqual(feedback["retries"], 1)
            self.assertEqual(feedback["operations"][0]["kind"], "orientation")
            self.assertAlmostEqual(feedback["min_effective_thickness"], .154)
            self.assertAlmostEqual(feedback["max_effective_thickness"], .154)
            self.assertTrue(receipt["automatic_thickness_reduction"])
            self.assertTrue(receipt["effective_thickness_verified"])
            self.assertTrue(receipt["swept_shell_audit"]["discrete_shell_contact_checked"])
            self.assertTrue(receipt["swept_shell_audit"]["actual_wedge_faces_verified"])
            self.assertEqual(receipt["swept_shell_audit"]["layer_shells"], 2)
            self.assertTrue(receipt["original_fill_audit"]["original_fill_verified"])
            self.assertGreater(report["min_wedge_jacobian_m3"], 0.)
            # A rehashed altered nonzero operation witness must fail
            # geometric replay, before the final report is trusted.
            archive = out / "fluid_prisms.npz"
            with np.load(archive, allow_pickle=False) as stored:
                data = {k: stored[k] for k in stored.files}
            record = json.loads(data["feedback_receipt"].tobytes().decode("utf-8"))
            witness = record["operations"][0]["triangles"]
            witness[0] = (witness[0]+1) % len(data["feedback_faces"])
            data["feedback_receipt"] = np.frombuffer(json.dumps(record).encode("utf-8"), dtype=np.uint8)
            np.savez_compressed(archive, **data)
            manifest_path = out / "manifest.json"
            manifest = load_json(manifest_path)
            manifest["sha256"][archive.name] = _hash(archive)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "recorded orientation witness differs"):
                check(out)
