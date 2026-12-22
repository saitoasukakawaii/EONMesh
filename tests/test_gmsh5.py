"""Exercise the Gmsh options used for the actual Tet4 fills, including CAD layers."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from eonmesh import cad, cad_plan, direct
from eonmesh.bundle import build, check
from eonmesh.config import load_json
from eonmesh.topology import audit_bundle
from eonmesh.viewer import EXAMPLES
from tests.test_direct_fsi import geometry

try:
    import gmsh
except (ImportError, OSError):
    gmsh = None

GMSH5 = gmsh is not None and gmsh.GMSH_API_VERSION_MAJOR >= 5
OPTIONS = ("Mesh.Algorithm3D", "General.NumThreads", "Mesh.MaxNumThreads3D")


class RecipeTests(unittest.TestCase):
    def test_algorithm_codes(self):
        for name, code in (("delaunay", 1), ("frontal", 4), ("pdel3d", 11)):
            self.assertEqual(cad.algorithm_id(name), code)

    def test_default_tetgen_and_explicit_serial(self):
        with patch("eonmesh.cad.os.cpu_count", return_value=12):
            self.assertEqual(cad.defaults({"type": "cad"}),
                             {"type": "cad", "algorithm": "tetgen", "threads": 8})
        for key in ("near_wall", "native_delaunay", "surface_slip"):
            self.assertEqual(cad.defaults({"type": "cad", key: {}})["algorithm"], "delaunay")
        settings = cad.meshing_options(cad.defaults({"type": "cad", "algorithm": "delaunay"}))
        self.assertEqual(tuple(settings[key] for key in OPTIONS), (1, 1, 1))

    def test_parallel_default_and_explicit_single_thread(self):
        with patch("eonmesh.cad.os.cpu_count", return_value=12):
            settings = cad.meshing_options({"algorithm": "pdel3d"})
            self.assertEqual(tuple(settings[key] for key in OPTIONS), (11, 4, 4))
            settings = cad.meshing_options({"algorithm": "pdel3d", "threads": 1})
            self.assertEqual(tuple(settings[key] for key in OPTIONS), (11, 1, 1))

    def test_serial_fallback_is_not_hidden_by_a_parallel_export(self):
        with cad.meshing_report({"algorithm": "pdel3d", "threads": 4}) as report:
            cad._record_fill(report, ["Done meshing 2D"])
            cad._record_fill(report, ["Delaunay of 100 points on 4 threads",
                                      "Done exporting 254 tets",
                                      "Warning: falling back to Delaunay (del3d)"])
        self.assertEqual(report["fills"], [dict(parallel_exports=1, observed_threads=[4],
                                                 serial_fallback=True)])

    def test_threads_must_be_positive_integers(self):
        for value in (True, False, 0, -1, 1025, 1.5, "2", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "threads"):
                direct.generate(dict(geometry(), algorithm="pdel3d", threads=value), 0.001)

    def test_cannot_request_tetgen_and_gmsh_fill_together(self):
        cfg = load_json(EXAMPLES / "layered-cad-fsi.json")["geometry"]
        with self.assertRaisesRegex(ValueError, "native_delaunay"):
            cad_plan.validate(dict(cfg, algorithm="pdel3d", native_delaunay={}))

    @unittest.skipIf(gmsh is None, "install eonmesh[cad]")
    def test_legacy_gmsh_rejects_parallel_before_generating(self):
        with (
            patch.object(gmsh, "GMSH_API_VERSION_MAJOR", 4),
            patch.object(gmsh.model.mesh, "generate") as generate,
        ):
            with self.assertRaisesRegex(ValueError, "Gmsh 5"):
                direct.generate(dict(geometry(), algorithm="pdel3d", threads=2), 0.001)
            generate.assert_not_called()


@unittest.skipUnless(GMSH5, "install Gmsh 5")
class ParallelFillTests(unittest.TestCase):
    @unittest.skipUnless(all(find_spec(p) for p in ("tetgen", "scipy", "igl")), "install eonmesh[reverse]")
    def test_default_both_plain_and_layered_use_tetgen(self):
        from eonmesh import surface

        for layered in (False, True):
            recipe = load_json(EXAMPLES / "gmsh-tetgen-fsi.json")
            geom = recipe["geometry"]
            geom["path"] = str(EXAMPLES / geom["path"])
            if not layered:
                del geom["boundary_layer"]
            with self.subTest(layered=layered), tempfile.TemporaryDirectory() as tmp:
                src, out = Path(tmp) / "case.json", Path(tmp) / "mesh"
                src.write_text(json.dumps(recipe))
                with (patch.object(gmsh.model.mesh, "generate", wraps=gmsh.model.mesh.generate) as mesh,
                      patch.object(surface, "_tetgen", wraps=surface._tetgen) as fill):
                    report = build(src, out)
                self.assertEqual([call.args[0] for call in mesh.call_args_list], [2])
                self.assertEqual(fill.call_count, 2)
                self.assertEqual(report, check(out))
                self.assertTrue(audit_bundle(out)["strict_pass"])
                self.assertIn("tetgen", load_json(out / "manifest.json")["dependencies"])

    def run_case(self, geom):
        if "path" in geom:
            geom["path"] = str(EXAMPLES / geom["path"])
        geom.update(algorithm="pdel3d", threads=2)
        calls = []
        generate = gmsh.model.mesh.generate

        def observe(dim):
            if dim == 3:
                calls.append(tuple(gmsh.option.getNumber(key) for key in OPTIONS))
            return generate(dim)

        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "case.json", Path(tmp) / "mesh"
            src.write_text(json.dumps(dict(version=1, units="mm", geometry=geom)))
            with patch.object(gmsh.model.mesh, "generate", side_effect=observe):
                report = build(src, out)
            self.assertEqual(calls, [(11, 2, 2)])
            self.assertEqual(report, check(out))
            self.assertGreater(report["interface_faces"], 0)
            self.assertTrue(audit_bundle(out)["strict_pass"])
            record = load_json(out / "manifest.json")["gmsh_meshing"]
            self.assertEqual(record["threads"], 2)
            if gmsh.isInitialized():
                self.assertEqual(record["fills"], [])
            else:
                self.assertTrue(record["fills"])
                self.assertTrue(all(f["parallel_exports"] and not f["serial_fallback"]
                                    for f in record["fills"]))
            if "boundary_layer" in geom:
                receipt = load_json(out / "direct.json")
                self.assertEqual(receipt["algorithm"], "pdel3d")
                if geom["type"] == "tube":
                    self.assertEqual(receipt["gmsh_algorithm3d"], 11)

    @unittest.skipUnless(find_spec("scipy"), "install eonmesh[direct]")
    def test_tube_restores_borrowed_model_and_options(self):
        if not gmsh.isInitialized():
            gmsh.initialize(readConfigFiles=False, interruptible=False)
            self.addCleanup(gmsh.finalize)
        before = gmsh.model.getCurrent()
        for key in OPTIONS:
            self.addCleanup(gmsh.option.setNumber, key, gmsh.option.getNumber(key))
            gmsh.option.setNumber(key, 1)
        self.run_case(geometry())
        self.assertEqual(gmsh.model.getCurrent(), before)
        for key in OPTIONS:
            self.assertEqual(gmsh.option.getNumber(key), 1)

    def test_cad_with_size_field(self):
        self.run_case(load_json(EXAMPLES / "cad-fsi.json")["geometry"])

    def test_cad_with_near_wall(self):
        self.run_case(load_json(EXAMPLES / "cad-near-wall-fsi.json")["geometry"])

    @unittest.skipUnless(find_spec("scipy") and find_spec("igl"), "install eonmesh[reverse]")
    def test_locked_cad_layers(self):
        self.run_case(load_json(EXAMPLES / "layered-cad-fsi.json")["geometry"])

    @unittest.skipUnless(find_spec("scipy") and find_spec("igl"), "install eonmesh[reverse]")
    def test_local_cad_layer_planning(self):
        geom = load_json(EXAMPLES / "planned-cad-fsi.json")["geometry"]
        del geom["target_tetrahedra"]
        self.run_case(geom)
