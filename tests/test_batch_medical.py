import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eonmesh.batch import _comparison, _variant, run_batch
from eonmesh.bundle import _hash
from eonmesh.config import load_json
from eonmesh.medical import check_medical
from eonmesh.surface_prep import inspect

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class BatchMedicalTests(unittest.TestCase):
    def test_batch_and_failed_case_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_json(EXAMPLES / "tube-fsi.json")
            cfg["geometry"].update(sectors=8, radial_layers=2, axial_size=5)
            write(root / "good.json", cfg)
            write(root / "bad.json", {**cfg, "quality": {"min_mean_ratio": 1}})
            write(root / "batch-input.json", {"version": 1, "cases": [
                {"name": "good", "recipe": "good.json"}, {"name": "bad", "recipe": "bad.json"}]})
            out = root / "out"
            receipt = run_batch(root / "batch-input.json", out)
            self.assertFalse(receipt["all_passed"])
            self.assertEqual(receipt["cases"]["good"]["status"], "passed")
            self.assertEqual(receipt["cases"]["bad"]["status"], "failed")
            self.assertEqual(receipt, load_json(out / "batch.json"))
            self.assertTrue((out / "good" / "manifest.json").is_file())

    def test_surface_overrides_preserve_geometry(self):
        cfg = load_json(EXAMPLES / "branch-fsi.json")
        new = _variant(cfg, {"backend": "netgen", "size": .4, "wall_smoothing_iterations": 7})
        self.assertEqual(new["geometry"]["ports"], cfg["geometry"]["ports"])
        self.assertEqual(new["geometry"]["wall"]["thickness"], cfg["geometry"]["wall"]["thickness"])
        self.assertNotIn("max_volume", new["geometry"])
        self.assertIn("max_volume", cfg["geometry"])
        with self.assertRaises(ValueError):
            _variant(cfg, {"thickness": 2})

    def test_medical_contract_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "geometry").mkdir()
            src = root / "geometry" / "lumen.obj"
            shutil.copyfile(EXAMPLES / "lumen.obj", src)
            openings = inspect(src)["openings"]
            ports = [{"id": v["id"], "tag": i, "name": f"port{i}", "center_mm": v["center"],
                      "area_mm2": v["area"]} for i, v in enumerate(openings, 1)]
            write(root / "anatomy.json", {"ports": ports, "wall_thickness_source": "not_provided"})
            write(root / "spatial.json", {"coordinate_system": "LPS", "units": "mm",
                                          "geometry_coordinates": "physical"})
            write(root / "eonmesh.json", {"version": 1, "units": "mm", "geometry": {
                "type": "surface", "path": "geometry/lumen.obj", "max_volume": .5,
                "ports": [{"id": p["id"], "tag": p["tag"]} for p in ports]}})
            write(root / "quality.json", {})
            write(root / "provenance.json", {})
            manifest = {"schema": "eonmedimage.medical-geometry-bundle", "version": 1,
                        "files": {p.relative_to(root).as_posix(): _hash(p)
                                  for p in root.rglob("*") if p.is_file()}}
            write(root / "manifest.json", manifest)
            self.assertEqual(check_medical(root)["source_sha256"], _hash(src))
            ports[0]["center_mm"][0] += .1
            write(root / "anatomy.json", {"ports": ports, "wall_thickness_source": "not_provided"})
            with self.assertRaisesRegex(ValueError, "checksum"):
                check_medical(root)
            manifest["files"]["anatomy.json"] = _hash(root / "anatomy.json")
            write(root / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "opening geometry"):
                check_medical(root)
