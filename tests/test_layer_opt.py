"""Column height, tangential quality, protected subsets and independent readback."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from eonmesh import layer_opt
from eonmesh.bundle import _hash, build, check
from eonmesh.config import load_json
from eonmesh.tet_angles import angle_margin
from eonmesh.topology import audit_bundle
from eonmesh.viewer import EXAMPLES


class TestColumnControls(unittest.TestCase):
    def test_settings(self):
        cfg = load_json(EXAMPLES / "column-fsi.json")
        self.assertEqual(layer_opt.settings(cfg)["patches"], [1, 2])
        for invalid in (
            dict(max_tilt_deg=-1),
            dict(max_tilt_deg=20),
            dict(max_tilt_deg=float("nan")),
            dict(patches=[]),
            dict(patches=[1, 1]),
            dict(patches=[3]),
            dict(target=0),
            dict(passes=True),
            dict(max_columns=0),
            dict(max_tilt_deg=0, reconnect=False),
            dict(reconnect=1),
            dict(foo="bar"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                layer_opt.settings(dict(cfg, layer_opt=invalid))
        with self.assertRaisesRegex(ValueError, "CAD"):
            layer_opt.settings(dict(cfg, geometry=dict(type="tube")))
        with self.assertRaisesRegex(ValueError, "CAD"):
            layer_opt.settings(dict(cfg, repair={}))

    def test_metrics_and_tangent_motion(self):
        tri = np.array([[[[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(0.75), 0]]]])
        np.testing.assert_allclose(layer_opt._tri_quality(tri), 1)
        x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0.02, 0.1, 0.2], [0, 0, 2]])
        t = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
        np.testing.assert_allclose(layer_opt._angles(x[t][None])[0], angle_margin(x, t), rtol=1e-12)


@unittest.skipUnless(all(find_spec(x) for x in ("scipy", "gmsh", "igl")), "CAD extras")
class TestColumnBundles(unittest.TestCase):
    def build_case(self, source, options=None):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cfg = load_json(EXAMPLES / (source + ".json"))
        cfg["geometry"]["path"] = str((EXAMPLES / cfg["geometry"]["path"]).resolve())
        if options is not None:
            cfg["layer_opt"] = options
        path = root / "input.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        out = root / "mesh"
        build(path, out)
        report = load_json(out / "layer_opt.json")
        old = meshio.read(out / "layer_before.vtu")
        new = meshio.read(out / "volume.vtu")
        return out, report, old, new

    def test_coupled_spr_and_columns(self):
        root, report, old, new = self.build_case("column-fsi")
        self.assertTrue(audit_bundle(root)["strict_pass"])
        self.assertTrue((root / "spr_before.vtu").is_file())
        self.assertGreater(report["changed_tetrahedra"], 0)
        self.assertGreater(report["moved_columns"], 0)
        self.assertLessEqual(report["max_tilt_deg"], 5 + 1e-8)
        direct = load_json(root / "direct.json")
        for m in direct["measurements"]:
            self.assertAlmostEqual(m["target_height_m"], m["min_height_m"], places=12)
            self.assertAlmostEqual(m["target_height_m"], m["max_height_m"], places=12)
        for k in ("RegionID", "LayerID", "LayerPatchID"):
            np.testing.assert_array_equal(new.cell_data[k][0], old.cell_data[k][0])
        ids = meshio.read(root / "boundaries.vtu").point_data["VolumeNodeID"].ravel() - 1
        np.testing.assert_array_equal(new.points[ids], old.points[ids])
        locked = old.cell_data["LayerID"][0] <= 0
        np.testing.assert_array_equal(old.cells[0].data[locked], new.cells[0].data[locked])
        for k in ("near_wall", "core"):
            a = report["before"][k]
            b = report["after"][k]
            self.assertLessEqual(b["below_target"], a["below_target"])
            self.assertGreaterEqual(b["mean_ratio"]["mean"] + 1e-11, a["mean_ratio"]["mean"])
        manifest = load_json(root / "manifest.json")
        for name in ("column_order.json", "layer_opt.json", "layer_before.vtu"):
            f = root / name
            backup = f.read_bytes()
            if name == "column_order.json":
                order = load_json(f)
                order[0] = order[1]
                f.write_text(json.dumps(order))
            elif name == "layer_opt.json":
                data = load_json(f)
                data["moved_columns"] += 1
                f.write_text(json.dumps(data))
            else:
                mesh = meshio.read(f)
                mesh.cell_data["LayerID"][0][-1] = 0
                mesh.write(f)
            manifest["sha256"][name] = _hash(f)
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "layer"):
                check(root)
            f.write_bytes(backup)
            manifest["sha256"][name] = _hash(f)

    def test_subset_reconnect_without_motion(self):
        root, report, old, new = self.build_case("local-cad-fsi", dict(patches=[1], max_tilt_deg=0))
        self.assertEqual(report["moved_nodes"], 0)
        np.testing.assert_array_equal(old.points, new.points)
        locked = old.cell_data["LayerPatchID"][0] != 1
        np.testing.assert_array_equal(old.cells[0].data[locked], new.cells[0].data[locked])
        self.assertEqual(report["before"]["patch_2"], report["after"]["patch_2"])
        self.assertNotIn("MetricMeanRatio", new.cell_data)
        check(root)

    def test_full_wall_without_reconnection(self):
        root, report, old, new = self.build_case(
            "layered-cad-fsi", dict(reconnect=False, max_columns=60)
        )
        self.assertLessEqual(report["candidate_columns"], 60)
        self.assertNotIn("LayerPatchID", new.cell_data)
        np.testing.assert_array_equal(old.cells[0].data, new.cells[0].data)
        self.assertTrue(audit_bundle(root)["strict_pass"])


if __name__ == "__main__":
    unittest.main()
