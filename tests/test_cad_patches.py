"""Independent interface patches, conforming terminations and offline validation."""

import contextlib
import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import cad_layers, cad_patches, cli
from eonmesh.bundle import _hash, _read, build, check
from eonmesh.config import load_json
from eonmesh.topology import audit_bundle
from eonmesh.viewer import EXAMPLES, figure

SAMPLE = EXAMPLES / "local-cad-fsi.json"


class LocalRecipeTests(unittest.TestCase):
    def test_selectors_and_settings(self):
        valid = dict(first_height=0.1, layers=2, surfaces=[1])
        for spec in (
            {"patches": []},
            {"patches": [{"layers": 1, "first_height": 1}]},
            {**valid, "surfaces": [1, 1]},
            {**valid, "surfaces": [True]},
            {**valid, "size": 1.0},
            {**valid, "ball": {"center": [0, 0, 1], "radius": 0}},
            {**valid, "max_layer_tetrahedra": False},
            {**valid, "growth": 0.4},
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                cad_layers.settings({"size": 1.0, "boundary_layer": spec})

    def test_adjacent_faces_and_order(self):
        pts = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        wall = np.array([[0, 1, 2], [2, 1, 3]])
        cfg = {
            "boundary_layer": {
                "patches": [
                    dict(surfaces=[7], layers=2, first_height=0.1),
                    dict(surfaces=[5], layers=1, first_height=0.15),
                ]
            }
        }
        profiles, _ = cad_layers.settings(cfg)
        p = cad_patches.plan(pts, wall, np.array([7, 5]), profiles, budget=11)
        np.testing.assert_array_equal(p.zone, [1, 1, 1, 2])
        np.testing.assert_array_equal(p.counts, [2, 2, 2, 1])
        np.testing.assert_array_equal(p.selected, [1, 2])
        with self.assertRaisesRegex(ValueError, "need 11"):
            cad_patches.plan(pts, wall, np.array([7, 5]), profiles, budget=10)

    def test_reverse_config(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "patches.json"
            settings = load_json(SAMPLE)["geometry"]["boundary_layer"]
            src.write_text(json.dumps(settings))
            args = ["reverse", "wall.stl", "-o", folder, "--layer-config", str(src), "--mesh"]
            with (
                patch("eonmesh.reverse.reverse", return_value={}) as reverse,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.main(args), 0)
            self.assertEqual(reverse.call_args.kwargs["boundary_layer"], settings)
            src.write_text("null")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(args), 1)


@unittest.skipUnless(
    all(find_spec(k) for k in ("gmsh", "scipy", "igl")), "install eonmesh[reverse]"
)
class PatchMeshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "recipe.json"
        self.out = Path(tmp.name) / "out"
        self.cfg = load_json(SAMPLE)
        self.geom = self.cfg["geometry"]
        self.geom["path"] = str(EXAMPLES / "two-solids.brep")
        self.layer = self.geom["boundary_layer"]

    def generate(self):
        self.src.write_text(json.dumps(self.cfg))
        return build(self.src, self.out)

    def test_local_layers_preserve_common_faces_and_control_total(self):
        import gmsh

        self.cfg["repair"] = dict(regions=[10], boundaries=[1], rings=2, target=0.85, max_moves=5)
        calls = []
        generate = gmsh.model.mesh.generate

        def observe(dim):
            self.assertFalse(len(gmsh.model.mesh.getElements(3)[0]))
            calls.append(dim)
            return generate(dim)

        with patch.object(gmsh.model.mesh, "generate", side_effect=observe):
            result = self.generate()
        self.assertEqual(calls, [2, 3])
        self.assertEqual(check(self.out), result)
        self.assertTrue(audit_bundle(self.out)["strict_pass"])
        receipt = load_json(self.out / "direct.json")
        self.assertGreater(receipt["transition_triangles"], 0)
        self.assertGreater(receipt["unlayered_triangles"], 0)
        self.assertLess(receipt["layer_tetrahedra"], receipt["full_coverage_tetrahedra"] // 3)
        self.assertEqual(
            receipt["layer_tetrahedra"], sum(p["tetrahedra"] for p in receipt["patches"])
        )
        self.assertEqual(len(receipt["measurements"]), 3)
        targets = {(1, 1): 0.065, (1, 2): 0.08125, (2, 1): 0.085}
        for row in receipt["measurements"]:
            key = row["patch_id"], row["layer_id"]
            np.testing.assert_allclose(
                [row["min_height_m"], row["max_height_m"]], targets[key] * 0.001, rtol=1e-9
            )
        mesh = _read(self.out / "volume.vtu")
        surface = _read(self.out / "boundaries.vtu")
        zones = mesh.cell_data["LayerPatchID"][0]
        levels = mesh.cell_data["LayerID"][0]
        np.testing.assert_array_equal(levels > 0, zones > 0)
        self.assertEqual(set(zones), {0, 1, 2})
        self.assertTrue(np.all(levels[zones == 2] == 1))
        self.assertEqual([c.type for c in mesh.cells], ["tetra"])
        self.assertEqual(set(surface.cell_data["CADFaceID"][0]), {0, 1})
        self.assertEqual(set(surface.cell_data["LayerPatchID"][0]), {0, 1, 2})
        if find_spec("plotly"):
            data = {"mesh": mesh, "boundary": surface, "line": None}
            for field in ["InterfacePatch", "LayerPatchID"]:
                self.assertGreaterEqual(len(figure(data, field, edges=False).data), 2)
        self.assertGreater(int((zones == 1).sum()), int((zones == 2).sum()))

    def test_fail_before_volume_mesh(self):
        patches = self.layer["patches"]
        for spec, message in [
            ({**self.layer, "max_layer_tetrahedra": 1}, "need .* layer tetrahedra"),
            (dict(first_height=0.16, layers=1, surfaces=[3]), "FSI interface"),
            (dict(first_height=0.16, layers=1, ball=dict(center=[30, 30, 30], radius=1)), "no new"),
            ({"patches": [patches[0], patches[0]]}, "overlapping"),
        ]:
            self.geom["boundary_layer"] = spec
            with (
                self.subTest(spec=spec),
                patch.object(cad_layers, "_fill", side_effect=AssertionError("volume fill")),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.generate()
            self.assertFalse(self.out.exists())

    def test_partial_rim_and_global_background(self):
        self.layer.update(dict(layers=1, first_height=0.07))
        self.layer["patches"] = [
            dict(
                surfaces=[1],
                ball=dict(center=[0, 1.8, 0], radius=1.4),
                first_height=0.05,
                layers=3,
                growth=1.2,
            )
        ]
        self.assertEqual(self.generate(), check(self.out))
        data = load_json(self.out / "direct.json")
        self.assertEqual([p["layers"] for p in data["patches"]], [3, 1])
        self.assertEqual(data["unlayered_triangles"], 0)
        self.assertTrue(audit_bundle(self.out)["strict_pass"])

    def test_partial_rim_without_background(self):
        self.geom["boundary_layer"] = dict(
            surfaces=[1], ball=dict(center=[0, 1.8, 0], radius=1.0), first_height=0.075, layers=2
        )
        self.assertEqual(self.generate(), check(self.out))
        self.assertTrue(audit_bundle(self.out)["strict_pass"])
        self.assertGreater(load_json(self.out / "direct.json")["unlayered_triangles"], 0)

    def test_offline_replay_rejects_rehashed_labels(self):
        self.generate()
        for name, field in (
            ("volume.vtu", "LayerPatchID"),
            ("boundaries.vtu", "CADFaceID"),
            ("boundaries.vtu", "LayerPatchID"),
        ):
            with self.subTest(name=name, field=field):
                file = self.out / name
                original = file.read_bytes()
                manifest = load_json(self.out / "manifest.json")
                backup = (self.out / "manifest.json").read_bytes()
                mesh = meshio.read(file)
                values = mesh.cell_data[field][0]
                values[np.flatnonzero(values == 1)[0]] = 2
                meshio.write(file, mesh)
                manifest["sha256"][name] = _hash(file)
                (self.out / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "patch|LayerPatchID|CAD layer report"):
                    check(self.out)
                file.write_bytes(original)
                (self.out / "manifest.json").write_bytes(backup)
