import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from eonmesh.batch import run_batch
from eonmesh.bundle import build
from eonmesh.config import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.cfg = load_json(EXAMPLES / "tube-fsi.json")
        self.cfg["geometry"].update(sectors=8, radial_layers=2, axial_size=5)
        self.recipe = self.root / "recipe.json"
        self.recipe.write_text(json.dumps(self.cfg))
        self.spec = self.root / "batch-input.json"
        self.spec.write_text(json.dumps({"version":1, "cases":[
            {"name":"one","recipe":"recipe.json"}]}))

    def run_case(self, name):
        return run_batch(self.spec, self.root / name, cache_dir=self.cache)

    @unittest.skipUnless(all(find_spec(p) for p in ("gmsh", "tetgen", "scipy", "igl")),
                         "install eonmesh[reverse]")
    def test_cad_cache_reuses_resolved_defaults(self):
        cfg = load_json(EXAMPLES / "gmsh-tetgen-fsi.json")
        geom = cfg["geometry"]
        geom["path"] = str(EXAMPLES / geom["path"])
        self.recipe.write_text(json.dumps(cfg))
        first = self.run_case("first")["cases"]["one"]
        self.assertEqual(first["status"], "passed", first)
        self.assertFalse(first["cache"]["reused"])
        resolved = load_json(self.root / "first" / "one" / "recipe.json")["geometry"]
        self.assertEqual(resolved["algorithm"], "tetgen")
        geom.update(algorithm="tetgen", threads=resolved["threads"])
        self.recipe.write_text(json.dumps(cfg))
        with patch("eonmesh.batch.build", side_effect=AssertionError("unexpected remesh")):
            second = self.run_case("second")["cases"]["one"]
        self.assertEqual(second["status"], "passed", second)
        self.assertTrue(second["cache"]["reused"])
        self.assertEqual(first["cache"]["key"], second["cache"]["key"])

    def test_reuse_without_remeshing_and_no_shared_output(self):
        first = self.run_case("first")
        self.assertTrue(first["all_passed"])
        self.assertFalse(first["cases"]["one"]["cache"]["reused"])
        with patch("eonmesh.batch.build", side_effect=AssertionError("unexpected remesh")):
            second = self.run_case("second")
        self.assertTrue(second["all_passed"])
        self.assertTrue(second["cases"]["one"]["cache"]["reused"])
        self.assertEqual(first["cases"]["one"]["quality"], second["cases"]["one"]["quality"])
        (self.root/"second"/"one"/"quality.json").write_text("{}")
        with patch("eonmesh.batch.build", side_effect=AssertionError("unexpected remesh")):
            self.assertTrue(self.run_case("third")["all_passed"])

    def test_interrupted_batch_keeps_completed_cases(self):
        self.spec.write_text(json.dumps({"version":1, "cases":[
            {"name":"one","recipe":"recipe.json"}, {"name":"two","recipe":"recipe.json",
             "repair":{"passes":1,"max_moves":10}}]}))
        count = 0

        def interrupt(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 2:
                raise KeyboardInterrupt
            return build(*args, **kwargs)

        with patch("eonmesh.batch.build", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_case("interrupted")
        self.assertFalse((self.root/"interrupted").exists())
        with patch("eonmesh.batch.build", wraps=build) as call:
            result = self.run_case("resumed")
        self.assertTrue(result["all_passed"])
        self.assertTrue(result["cases"]["one"]["cache"]["reused"])
        self.assertFalse(result["cases"]["two"]["cache"]["reused"])
        self.assertEqual(call.call_count, 1)

    def test_input_change_invalidates_and_tampering_rejected(self):
        first = self.run_case("first")
        key = first["cases"]["one"]["cache"]["key"]
        self.cfg["geometry"]["axial_size"] = 4
        self.recipe.write_text(json.dumps(self.cfg))
        second = self.run_case("second")
        self.assertTrue(second["all_passed"])
        self.assertNotEqual(key, second["cases"]["one"]["cache"]["key"])
        self.assertFalse(second["cases"]["one"]["cache"]["reused"])
        self.cfg["geometry"]["axial_size"] = 5
        self.recipe.write_text(json.dumps(self.cfg))
        (self.cache/key/"bundle"/"quality.json").write_text("{}")
        with patch("eonmesh.batch.build", side_effect=AssertionError("corrupt entry must fail closed")):
            failed = self.run_case("corrupt")
        self.assertFalse(failed["all_passed"])
        self.assertIn("checksum", failed["cases"]["one"]["error"])

    def test_separate_cache_and_destination(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            run_batch(self.spec, self.root/"out", cache_dir=self.root/"out"/"cache")
