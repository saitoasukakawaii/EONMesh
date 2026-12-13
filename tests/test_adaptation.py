"""Independent checks of exported surfaces, centerlines and adapted element sizes."""

import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import adapt, bundle

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def available(*names):
    return all(find_spec(name) is not None for name in names)


LINES = available("scipy", "skimage", "vtkmodules")
MMG = available("scipy", "igl") and bool(
    available("mmg3d") or shutil.which("mmg3d") or shutil.which("mmg3d_O3")
)


def recipe(name):
    cfg = json.loads((EXAMPLES / f"{name}.json").read_text())
    geometry = cfg["geometry"]
    if "path" in geometry:
        geometry["path"] = str(EXAMPLES / geometry["path"])
    return cfg


def volumes(path):
    mesh = meshio.read(path / "volume.vtu")
    xyz = mesh.points[mesh.cells_dict["tetra"]] * 1000
    signed_mm3 = np.linalg.det(xyz[:, 1:] - xyz[:, :1]) / 6
    np.testing.assert_array_less(0, signed_mm3)
    np.testing.assert_allclose(signed_mm3, mesh.cell_data["Volume_m3"][0] * 1e9, rtol=1e-11)
    return signed_mm3, mesh.cell_data["RegionID"][0], xyz.mean(axis=1)


def labeled_triangles(path):
    surface = meshio.read(path / "boundaries.vtu")
    coordinates = surface.points[surface.cells_dict["triangle"]].round(14)
    return sorted(
        (sorted(map(tuple, triangle)), int(tag), int(other))
        for triangle, tag, other in zip(
            coordinates, surface.cell_data["BoundaryID"][0], surface.cell_data["OtherSideID"][0]
        )
    )


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_case(self, cfg, name):
        path = self.root / f"{name}.json"
        out = self.root / name
        path.write_text(json.dumps(cfg))
        self.assertEqual(bundle.build(path, out), bundle.check(out))
        return out

    def test_invalid_combinations_publish_nothing(self):
        for options in (
            {"mode": "uniform"},
            {"mode": "uniform", "size": 1.0, "preserve_surface": False},
            {"mode": "uniform", "size": 1.0, "gradation": 0.9},
            {"mode": "centerline"},
            {"mode": "optimize", "size": 1.0},
            {"mode": "optimize", "max_volume_change": -1},
        ):
            cfg = recipe("mmg-fsi")
            cfg["adapt"] = options
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_case(cfg, "invalid")
            self.assertFalse((self.root / "invalid").exists())
        for name in ("dissection", "hybrid"):
            cfg = recipe(name)
            cfg["adapt"] = {"mode": "optimize"}
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_case(cfg, "invalid")
            self.assertFalse((self.root / "invalid").exists())

    @unittest.skipUnless(available("scipy"), "requires SciPy")
    def test_locked_surface_rejects_motion_retriangulation_or_relabeling(self):
        p = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
        f = np.array([[0, 1, 2], [2, 3, 0]])
        tags = np.array([1, 3])
        original = p, f, tags
        adapt._check_surfaces(original, (p[::-1], 3 - f, tags), 1e-12)
        for new in (
            (p + 1e-5, f, tags),
            (p, np.array([[0, 1, 3], [1, 2, 3]]), tags),
            (p, f, tags[::-1]),
        ):
            with self.assertRaisesRegex(ValueError, "locked"):
                adapt._check_surfaces(original, new, 1e-12)

    @unittest.skipUnless(MMG, "requires MMG3D, SciPy and libigl")
    def test_uniform_and_optimize_keep_all_fsi_patches(self):
        cfg = recipe("mmg-fsi")
        uniform = cfg.pop("adapt")
        original = self.run_case(cfg, "original")
        locked = labeled_triangles(original)
        for options, flag in ((uniform, "-sol"), ({"mode": "optimize"}, "-optim")):
            mode = options["mode"]
            with self.subTest(mode=mode):
                out = self.run_case({**cfg, "adapt": options}, mode)
                audit = json.loads((out / "adaptation.json").read_text())
                self.assertEqual(audit["mode"], mode)
                self.assertIn("-nosurf", audit["arguments"])
                self.assertIn(flag, audit["arguments"])
                self.assertEqual(labeled_triangles(out), locked)
                v, regions, _ = volumes(out)
                self.assertEqual(len(v), audit["after"]["tetrahedra"])
                if mode == "uniform":
                    self.assertGreater(len(v), audit["before"]["tetrahedra"])
                # Dodecagonal prisms of length 8 mm with radii 2 and 2.5 mm.
                for region, expected in ((10, 96), (20, 54)):
                    self.assertAlmostEqual(v[regions == region].sum(), expected, places=10)
                    self.assertAlmostEqual(
                        audit["relative_volume_change"][str(region)], 0, places=12
                    )

    @unittest.skipUnless(MMG and LINES, "requires MMG and centerline extras")
    def test_adaptation_resolves_stenosis(self):
        cfg = recipe("adaptive")
        out = self.run_case(cfg, "adaptive")
        settings = cfg["centerline"]
        lines = meshio.read(out / "centerline.vtu")
        x = lines.points[:, 0] * 1000
        radius = lines.point_data["Radius_m"] * 1000
        sizes = lines.point_data["TargetSize_m"] * 1000
        np.testing.assert_allclose(
            sizes,
            np.clip(
                2 * radius / settings["samples_per_diameter"],
                settings["min_size"],
                settings["max_size"],
            ),
        )
        self.assertLessEqual(abs(x[radius.argmin()] - 9), 2 * settings["spacing"])
        # Caps must not act as walls when computing radii near the two ends.
        self.assertGreater(min(radius[0], radius[-1]), 2.5)
        self.assertAlmostEqual(radius.min(), 1.7, delta=0.35)

        def neck_vs_wide(position, values):
            neck = np.median(values[np.abs(position - 9) < 1])
            for center in (2.5, 15.5):
                wide = np.median(values[np.abs(position - center) < 1.5])
                self.assertLess(neck, 0.8 * wide)

        neck_vs_wide(x, sizes)
        # Check physical cell volumes by axial position, separately from requested sizes.
        v, _, centroids = volumes(out)
        neck_vs_wide(centroids[:, 0], v)
        audit = json.loads((out / "adaptation.json").read_text())
        self.assertIn("-sol", audit["arguments"])
        self.assertNotIn("-nosurf", audit["arguments"])
        self.assertLessEqual(
            abs(audit["relative_volume_change"]["10"]), cfg["adapt"]["max_volume_change"]
        )

    @unittest.skipUnless(MMG and LINES, "requires MMG and centerline extras")
    def test_unlocked_adaptation_rejects_volume_drift(self):
        cfg = recipe("adaptive")
        cfg["adapt"]["max_volume_change"] = 0
        with self.assertRaisesRegex(ValueError, "volume change"):
            self.run_case(cfg, "drift")
        self.assertFalse((self.root / "drift").exists())

    @unittest.skipUnless(
        LINES and available("tetgen", "igl"), "requires surface and centerline extras"
    )
    def test_branch_paths_reach_correct_outlets(self):
        cfg = recipe("branch-fsi")
        cfg["centerline"] = dict(spacing=0.1, min_size=0.1, max_size=0.5, samples_per_diameter=6)
        out = self.run_case(cfg, "branches")
        lines = meshio.read(out / "centerline.vtu")
        tags = lines.cell_data["OutletID"][0]
        self.assertEqual(set(tags), {101, 102})
        for tag, end_x in ((101, -2.4), (102, 2.4)):
            edges = lines.cells_dict["line"][tags == tag]
            np.testing.assert_array_equal(edges[1:, 0], edges[:-1, 1])
            trace = lines.points[np.r_[edges[:, 0], edges[-1, 1]]] * 1000
            np.testing.assert_allclose(trace[0], [0, 0, -3], atol=0.15)
            np.testing.assert_allclose(trace[-1], [end_x, 0, 3.25], atol=0.15)
            np.testing.assert_allclose(np.linalg.norm(np.diff(trace, axis=0), axis=1), 0.1)
        fragment = json.loads((out / "eonsim.json").read_text())
        self.assertEqual(fragment["fsi"]["domains"]["pressure_tags"], [101, 102])

    @unittest.skipUnless(available("tetgen", "netgen", "igl"), "requires Netgen and TetGen extras")
    def test_netgen_and_tetgen_recover_same_polygonal_lumen(self):
        results = []
        for name in ("netgen-fsi", "surface-fsi"):
            out = self.run_case(recipe(name), name)
            v, regions, _ = volumes(out)
            self.assertEqual(set(regions), {10, 20})
            surface = meshio.read(out / "boundaries.vtu")
            tags = surface.cell_data["BoundaryID"][0]
            self.assertEqual(set(tags), {1, 2, 3, 11, 12, 14})
            self.assertTrue(np.all(surface.cell_data["OtherSideID"][0][tags == 3] == 13))
            p, q, r = surface.points[surface.cells_dict["triangle"].T] * 1000
            area = np.linalg.norm(np.cross(q - p, r - p), axis=1) / 2
            results.append([v[regions == 10].sum(), *(area[tags == t].sum() for t in (1, 2, 3))])
        # The OBJ uses a regular octagon of radius 2 mm and length 5 mm.
        # Solid extrusion depends on the discrete surface normals of each backend.
        cap = 8 * np.sqrt(2)
        wall = 5 * 8 * 4 * np.sin(np.pi / 8)
        np.testing.assert_allclose(results[0], [5 * cap, cap, cap, wall], rtol=1e-8)
        np.testing.assert_allclose(results[1], results[0], rtol=1e-10)
