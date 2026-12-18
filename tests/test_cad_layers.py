"""Prescribed Tet4 layers on a shared CAD interface."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import cad_layers
from eonmesh.bundle import _hash, _read, build, check
from eonmesh.config import load_json, recipe
from eonmesh.quality import analyze
from eonmesh.topology import audit_bundle

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SAMPLE = EXAMPLES / "layered-cad-fsi.json"


class LayerRecipeTests(unittest.TestCase):
    def test_invalid_settings(self):
        for extra in (
            {"growth": 0.8},
            {"layers": 0},
            {"layers": True},
            {"layers": 1.5},
            {"first_height": 0},
            {"smoothing_iterations": -1},
            {"unknown": 0},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                cad_layers.settings({"boundary_layer": {"layers": 2, "first_height": 0.1, **extra}})

    def test_incompatible_workflows(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "case.json"
            for key, val in (
                ("near_wall", {}),
                ("surface_slip", {}),
                ("kernel", "native"),
                ("algorithm", "frontal"),
                ("adapt", {}),
                ("meshopt", {}),
            ):
                cfg = load_json(SAMPLE)
                cfg["geometry"]["path"] = str(EXAMPLES / "two-solids.brep")
                dest = cfg if key in ("adapt", "meshopt") else cfg["geometry"]
                dest[key] = val
                path.write_text(json.dumps(cfg))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "CAD"):
                    recipe(path)


@unittest.skipUnless(
    all(find_spec(k) for k in ("gmsh", "scipy", "igl")), "install eonmesh[reverse]"
)
class LayerMeshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "case.json"
        self.out = Path(tmp.name) / "out"
        self.cfg = load_json(SAMPLE)
        self.geom = self.cfg["geometry"]
        self.geom["path"] = str(EXAMPLES / "two-solids.brep")

    def generate(self):
        self.src.write_text(json.dumps(self.cfg))
        return build(self.src, self.out)

    def test_surface_then_single_delaunay_and_local_repair(self):
        import gmsh

        self.cfg["repair"] = dict(regions=[10], boundaries=[1], rings=3, target=0.85, max_moves=10)
        self.geom["refinement_balls"] = [dict(center=[1, 0, 0], radius=0.5, size=0.35)]
        calls = []
        generate = gmsh.model.mesh.generate

        def observe(dim):
            self.assertFalse(len(gmsh.model.mesh.getElements(3)[0]))
            calls.append(dim)
            if dim == 3:
                self.assertEqual(gmsh.option.getNumber("Mesh.Algorithm3D"), 1)
            return generate(dim)

        with patch.object(gmsh.model.mesh, "generate", side_effect=observe):
            report = self.generate()
        self.assertEqual(calls, [2, 3])
        self.assertEqual(check(self.out), report)
        self.assertTrue(audit_bundle(self.out)["strict_pass"])
        self.assertEqual(set(report["patches"]), {"1", "2", "3", "11", "12", "13", "14"})
        volume = _read(self.out / "volume.vtu")
        self.assertEqual([block.type for block in volume.cells], ["tetra"])
        layer = volume.cell_data["LayerID"][0]
        self.assertEqual(set(layer), {-1, 0, 1, 2})
        data = load_json(self.out / "direct.json")
        self.assertEqual(data["columns"], report["interface_nodes"])
        self.assertEqual(data["triangles_per_shell"], report["interface_faces"])
        for row, h in zip(data["measurements"], [0.06, 0.075], strict=True):
            self.assertEqual(row["tetrahedra"], 3 * report["interface_faces"])
            np.testing.assert_allclose(
                [row["min_height_m"], row["max_height_m"]], h * 0.001, atol=1e-14, rtol=0
            )
        points = _read(self.out / "repair_before.vtu").points
        locked = np.unique(volume.cells[0].data[layer != 0])
        np.testing.assert_array_equal(points[locked], volume.points[locked])
        data["measurements"][0]["min_height_m"] *= 0.8
        (self.out / "direct.json").write_text(json.dumps(data))
        manifest = load_json(self.out / "manifest.json")
        manifest["sha256"]["direct.json"] = _hash(self.out / "direct.json")
        (self.out / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "CAD layer report"):
            check(self.out)

    def test_one_layer_replay_rejects_offset_connectivity_and_label_changes(self):
        self.geom["boundary_layer"]["layers"] = 1
        report = self.generate()
        volume = _read(self.out / "volume.vtu")
        points = volume.points
        cells = volume.cells[0].data
        regions = volume.cell_data["RegionID"][0]
        layer = volume.cell_data["LayerID"][0]
        a = analyze(points, cells, regions)
        tags = _read(self.out / "boundaries.vtu").cell_data["BoundaryID"][0]

        def replay():
            return cad_layers.audit(self.geom, 0.001, points, cells, regions, layer, a, tags)

        self.assertEqual(replay()["layers"], 1)
        n = report["interface_nodes"]
        interior = np.setdiff1d(np.arange(n, 2 * n), a.faces[a.neighbors < 0])[0]
        point = points[interior].copy()
        points[interior, 0] += 0.000001
        with self.assertRaisesRegex(ValueError, "offset"):
            replay()
        points[interior] = point
        i, j = np.flatnonzero(layer == 1)[:2]
        old = cells[i].copy()
        cells[i] = cells[j]
        with self.assertRaisesRegex(ValueError, "tetrahedra"):
            replay()
        cells[i] = old
        k = np.flatnonzero((tags == 1) & (layer[a.owners] == 1))[0]
        tags[k] = 2
        with self.assertRaises(ValueError):
            replay()
        layer[i] = -1
        with self.assertRaisesRegex(ValueError, "LayerID"):
            replay()

    def test_legacy_full_wall_height_rounding_in_si_units(self):
        self.geom["boundary_layer"].update(first_height=0.16, growth=1.25)
        self.generate()
        offsets = np.array([0.0, 0.16, 0.36]) * 0.001
        actual = load_json(self.out / "direct.json")["measurements"]
        self.assertEqual([r["target_height_m"] for r in actual], list(np.diff(offsets)))

    def test_impossible_offset_rejected_before_volume_fill(self):
        self.geom["boundary_layer"]["first_height"] = 10
        with patch.object(
            cad_layers, "_fill", side_effect=AssertionError("unexpected volume fill")
        ):
            with self.assertRaisesRegex(ValueError, "reversed|inverted|intersect"):
                self.generate()
        self.assertFalse(self.out.exists())
