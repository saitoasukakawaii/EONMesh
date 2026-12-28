"""Variable-count transitions and source-bound replay, including real FSI."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh.adaptive_front import advance, assemble, settings
from eonmesh.bundle import _hash, build, check
from eonmesh.prisms import reconstruct
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.surface import fill_core
from tests.test_branch_repair import _pinch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MESHER = all(find_spec(pkg) for pkg in ("igl", "tetgen", "scipy"))


class FrontTests(unittest.TestCase):
    def test_reject_bad_stair_controls(self):
        for bad in (
            {"min_layers": 0},
            {"min_layers": 4},
            {"max_retries": True},
            {"split_above_deg": 0},
            {"tip_angle_deg": 35},
            {"split_above_deg": 65, "tip_angle_deg": 95},
            {"min_full_coverage": 1.1},
            {"local_limits": [{"center": [1, 2, 3], "radius": 1, "layers": False}]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                settings({"layers": 3, "adaptive_front": bad})
        with self.assertRaisesRegex(ValueError, "fixed-count"):
            settings({"layers": 3, "adaptive_front": {}, "branch_repair": {}})

    @unittest.skipUnless(MESHER, "requires TetGen, CGAL and SciPy")
    def test_auto_drop_leaves_existing_layers_unstretched(self):
        src = _pinch()
        policy = dict(thickness=0.35, layers=3, adaptive_front={}, wall_spacing={})
        layer = advance(*src, policy, 0.001)
        self.assertEqual(layer.report["events"][0]["reason"], "contact")
        self.assertTrue(np.any(layer.heights == 2))
        self.assertTrue(np.any(layer.heights == 3))
        self.assertTrue((np.ptp(layer.heights, axis=1) <= 1).all())
        lengths = np.linalg.norm(np.diff(layer.xyz[layer.rings], axis=0), axis=2)
        np.testing.assert_allclose(lengths[lengths > 0], 0.35 / 3)
        self.assertGreater(len(layer.pyramids), 0)
        self.assertGreater(layer.report["transition_tets"], 0)
        _, plc = layer.plc()
        xyz, cells, _, tags, info = assemble(src, layer, fill_core(*plc, dict(max_volume=4)))
        regions = np.full(len(cells), 10)
        w, g = info.pop("wedges"), info.pop("tetra_ids")
        mixed, _, report = reconstruct(
            xyz * 0.001,
            cells,
            regions,
            analyze(xyz * 0.001, cells, regions),
            tags,
            {"boundary_layer": policy},
            w,
            g,
            scale=0.001,
            feedback=info,
        )
        self.assertEqual(set(mixed.cells_dict), {"tetra", "wedge", "pyramid"})
        self.assertTrue(report["min_pyramid_reduced_jacobian_m3"] > 0)
        for guard in ({"min_full_coverage": 1}, {"min_layers": 3}, {"max_retries": 0}):
            with self.subTest(guard=guard), self.assertRaises(ValueError):
                advance(*src, {**policy, "adaptive_front": guard}, 0.001)

    @unittest.skipUnless(MESHER, "requires TetGen, CGAL and SciPy")
    @unittest.skipUnless(find_spec("vtk") and find_spec("skimage"), "requires centerline extras")
    def test_actual_branch_and_taper(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mesh"
            result = build(EXAMPLES / "branch-front-fsi.json", out)
            with patch("eonmesh.surface._tetgen", side_effect=AssertionError):
                self.assertEqual(check(out), result)
            r = load_json(out / "prisms.json")
            front = r["adaptive_front"]
            self.assertGreater(front["split_wall_nodes"], 0)
            self.assertEqual(front["full_layer_coverage"], 1)
            self.assertGreater(r["wall_spacing"]["face_coverage"], 0.995)
            self.assertGreater(r["min_pyramid_reduced_jacobian_m3"], 0)
            self.assertGreater(front["transition_tets"], 0)
            self.assertGreater(front["transition_pyramids"], 0)
            self.assertGreater(r["min_wedge_jacobian_m3"], 0)

    @unittest.skipUnless(MESHER, "requires TetGen, CGAL and SciPy")
    def test_crease_end_sectors_preserve_interface_and_pass_spacing(self):
        from eonmesh import mixed_fe
        from eonmesh.partition import _load
        from eonmesh.surface import prepare_surface

        recipe = EXAMPLES / "branch-tips-fsi.json"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tips"
            self.assertEqual(build(recipe, out), check(out))
            r = load_json(out / "prisms.json")
            front = r["adaptive_front"]
            self.assertEqual(front["three_sector_tips"], 2)
            self.assertEqual(front["reduced_nodes"], 0)
            self.assertEqual(r["wall_spacing"]["area_coverage"], 1)
            self.assertLess(r["wall_spacing"]["layers"][0]["angle_deg"]["max"], 40.0)
            self.assertGreater(r["wall_spacing"]["layers"][0]["fraction_of_design"]["min"], 0.75)
            p, _, _, a, tags, _ = _load(out)
            self.assertGreater(a.mean_ratio.min(), 0.05)
            cfg = load_json(recipe)["geometry"]
            src = prepare_surface(cfg, EXAMPLES / "branch.obj")

            def canonical(faces):
                return {tuple(sorted(map(tuple, face))) for face in faces}

            self.assertEqual(
                canonical(p[a.faces[tags == 3]]),
                canonical(src.points[src.faces[src.tags == 3]] * 0.001),
            )
            _, _, info = mixed_fe.assemble(
                meshio.read(out / "layered.vtu"), load_json(EXAMPLES / "mixed-fe.json")
            )
            self.assertEqual(info["unresolved_quadrature"], 0)
            self.assertGreater(info["transitions"]["pyramid/wedge"], 0)
            self.assertLess(info["relative_affine_error"], 1.0e-10)

    @unittest.skipUnless(MESHER, "requires TetGen, CGAL and SciPy")
    def test_graded_port_and_evidence_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mesh"
            self.assertEqual(build(EXAMPLES / "stair-fsi.json", out), check(out))
            surface = meshio.read(out / "layered_boundaries.vtu")
            mask = surface.cell_data_dict["BoundaryID"]["triangle"] == 3
            counts = surface.cell_data_dict["MinLayerCount"]["triangle"][mask]
            self.assertEqual(set(counts), {1, 2, 3})
            self.assertTrue((surface.cell_data_dict["SpacingPass"]["triangle"][mask] == 1).all())
            archive = out / "fluid_prisms.npz"
            with np.load(archive, allow_pickle=False) as z:
                data = dict(z)
            data["adaptive_nodes"] = data["adaptive_nodes"][::-1]
            np.savez_compressed(archive, **data)
            path = out / "manifest.json"
            record = load_json(path)
            record["sha256"][archive.name] = _hash(archive)
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "adaptive layer replay"):
                check(out)
