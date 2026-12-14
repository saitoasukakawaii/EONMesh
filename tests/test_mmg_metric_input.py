"""MMG metric input and retained source-graph acceptance regressions."""
import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import adapt, bundle
from eonmesh.metric import file_values
from eonmesh.mmg_metric_input import (
    FIELD, RAW_FIELD, prepare, settings, verify_snapshot, write_snapshot,
)
from eonmesh.quality import analyze


def source_state():
    p = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    t = np.array([[0, 1, 2, 3]])
    r = np.array([10])
    a = analyze(p, t, r)
    return p, t, r, a, np.full(len(a.faces), 3)


def policy():
    return {"mode": "anisotropic", "metric": np.eye(3).tolist(),
            "quality_guard": {}, "metric_gradation": {"factor": 1.3, "max_log_change": 3.}}


def varying():
    return np.array([np.eye(3), np.diag([4., 1., 2.]), np.eye(3), np.eye(3)])


class MMGMetricInputTests(unittest.TestCase):
    def test_invalid_controls_and_incompatible_modes(self):
        base = policy()
        for options in (
                {"mode": "uniform"}, {"domain": "fluid"}, {"preserve_surface": False},
                {"metric_gradation": {"factor": 1.}},
                {"metric_gradation": {"anchors": "unknown"}},
                {"metric_gradation": {"max_passes": True}},
                {"metric_gradation": {"max_log_change": -1.}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                settings({**base, **options})
        del base["quality_guard"]
        with self.assertRaisesRegex(ValueError, "quality_guard"):
            settings(base)

    def test_constant_metric_anchors_are_exact_noop(self):
        state = source_state()
        cfg = policy()
        cfg["metric_gradation"]["anchors"] = "boundary"
        raw, actual, report = prepare(state, cfg, 1., None)
        np.testing.assert_array_equal(raw, actual)
        self.assertEqual(report["anchored_nodes"], 4)
        self.assertEqual(report["graph_edges"], 6)
        self.assertEqual(report["max_log_change"], 0.)
        self.assertFalse(report["output_mesh_gradation_verified"])

    def test_snapshot_verification_without_optimizer_and_forged_tensor(self):
        state, cfg = source_state(), policy()
        raw = varying()
        with tempfile.TemporaryDirectory() as d, patch(
                "eonmesh.mmg_metric_input.field", return_value=raw):
            path = Path(d)/"metric.vtu"
            first, actual, report = prepare(state, cfg, 1., None)
            self.assertGreater(report["initial_max_jump"], report["jump_limit"])
            self.assertLessEqual(report["final_max_jump"],
                                 report["jump_limit"]+report["absolute_tolerance"])
            write_snapshot(path, state[0], first, actual)
            audit = {"metric": report["supplied_metric"], "metric_gradation": report}
            with patch("eonmesh.metric_gradation.smooth", side_effect=AssertionError("search rerun")):
                self.assertEqual(verify_snapshot(path, state, cfg, 1., None, audit), report)
            # Retain valid raw tensors but replace supplied field by an
            # inadmissible field. The independent graph audit must reject it.
            write_snapshot(path, state[0], raw, raw)
            with self.assertRaisesRegex(ValueError, "failed source-graph"):
                verify_snapshot(path, state, cfg, 1., None, audit)

    @unittest.skipUnless(find_spec("scipy"), "surface identity audit needs SciPy")
    def test_actual_sol_writer_uses_smoothed_not_raw_tensors(self):
        p, t, r, a, tags = source_state()
        cfg, raw = policy(), varying()
        with tempfile.TemporaryDirectory() as d, patch(
                "eonmesh.mmg_metric_input.field", return_value=raw):
            path = Path(d)/"metric.vtu"

            def capture(root, args):
                self.assertIn("-sol", args)
                self.assertIn("-nosurf", args)
                snapshot = meshio.read(path)
                supplied = snapshot.point_data[FIELD].reshape(-1, 3, 3)
                np.testing.assert_array_equal(snapshot.point_data[RAW_FIELD].reshape(-1, 3, 3), raw)
                text = (root/"metric.sol").read_text().splitlines()
                self.assertEqual(text[:5], ["MeshVersionFormatted 2", "Dimension 3",
                                          "SolAtVertices", "4", "1 3"])
                written = np.array([[float(x) for x in row.split()] for row in text[5:-1]])
                np.testing.assert_array_equal(written, file_values(supplied))
                self.assertFalse(np.array_equal(written, file_values(raw)))
                # Isolate serialization from external backend quality.
                return meshio.Mesh(p, [("triangle", a.faces), ("tetra", t)],
                                   cell_data={"medit:ref": [tags, r]}), "capture"

            with patch("eonmesh.adapt._run", side_effect=capture), patch(
                    "eonmesh.collision.check_intersections"):
                result = adapt.remesh(p, t, r, a, tags, cfg, 1., metric_snapshot=path)
            self.assertEqual(result[-1]["mmg3d"], "capture")
            verify_snapshot(path, (p, t, r, a, tags), cfg, 1., None, result[-1])

    @unittest.skipUnless(find_spec("scipy") and find_spec("igl") and
                         (find_spec("mmg3d") or shutil.which("mmg3d") or shutil.which("mmg3d_O3")),
                         "requires real MMG3D backend")
    def test_real_mmg_bundle_roundtrip(self):
        example = Path(__file__).resolve().parents[1]/"examples"/"mmg-fsi.json"
        cfg = json.loads(example.read_text())
        cfg["adapt"] = {"mode": "anisotropic", "metric": [[1., .05, 0.], [.05, 1.5, 0.], [0., 0., 1.5]],
                        "preserve_surface": True, "metric_gradation": {"anchors": "boundary"},
                        "quality_guard": {"on_degradation": "rollback", "max_min_drop": 1,
                                          "max_p05_drop": 1, "max_mean_drop": 1}}
        cfg["quality"]["min_mean_ratio"] = 0
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"recipe.json"
            out = Path(d)/"mesh"
            path.write_text(json.dumps(cfg))
            self.assertEqual(bundle.build(path, out), bundle.check(out))
            audit = json.loads((out/"adaptation.json").read_text())
            self.assertTrue(audit["metric_gradation"]["source_graph_verified"])
            self.assertGreater(audit["metric_gradation"]["anchored_nodes"], 0)
            self.assertEqual(audit["metric_gradation"]["max_log_change"], 0.)
            m = meshio.read(out/"adaptation_metric.vtu")
            np.testing.assert_array_equal(m.point_data[FIELD], m.point_data[RAW_FIELD])
            # Readback uses the retained tensor field and never reruns search.
            with patch("eonmesh.metric_gradation.smooth", side_effect=AssertionError("search rerun")):
                bundle.check(out)


if __name__ == "__main__":
    unittest.main()
