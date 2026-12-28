import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.bundle import build, check
from eonmesh.repair import relocate, settings, verify_geometry
from eonmesh.tet_smoothing import shape
from eonmesh.untangle import untangle


class TetSmoothingTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array(
            [
                [0.0, 0, 0],
                [1.0, 0, 0],
                [0.5, np.sqrt(3) / 2, 0],
                [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)],
                [0.46, 0.17, 0.03],
            ]
        )
        self.t = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
        self.r = np.full(4, 10)

    def test_wcn_gradient_and_metric(self):
        from eonmesh.tet_smoothing import wcn_energy, wcn_gradient, wcn_settings

        m = [[1.2, 0.5, 0.0], [0.5, 2.0, 0.3], [0.0, 0.3, 3.0]]
        cfg = wcn_settings({"metric": m, "power": 6})
        x = self.p[-1]
        opposite = self.p[self.t[self.t != 4].reshape(-1, 3)]
        g = wcn_gradient(x, opposite, cfg)

        def value(v):
            points = self.p.copy()
            points[-1] = v
            return np.log(wcn_energy(shape(points, self.t, "wcn", cfg), cfg))

        eps = 1e-7
        numeric = [(value(x + d) - value(x - d)) / (2 * eps) for d in np.eye(3) * eps]
        np.testing.assert_allclose(g, numeric, rtol=1e-6, atol=1e-7)
        scores = shape(self.p, self.t, "wcn", cfg)
        np.testing.assert_allclose(scores, shape(self.p, self.t[:, ::-1], "wcn", cfg))
        np.testing.assert_allclose(
            scores, shape(self.p @ np.linalg.cholesky(m), self.t, "condition")
        )
        stretch = self.p * np.array([1.0, 1.0, 3.0])
        axis = wcn_settings({"metric": np.diag([1.0, 1.0, 1 / 9]).tolist()})
        self.assertAlmostEqual(shape(stretch, np.arange(4)[None], "wcn", axis)[0], 1.0)

    def test_wcn_selection_blend_and_freeze(self):
        for method in ("wcn", "equipotential"):
            cfg = dict(objective="wcn", wcn={"min_dihedral_deg": 25}, methods=[method], target=0.95)
            moved, _, report = relocate(self.p, self.t, self.r, None, cfg)
            self.assertFalse(np.array_equal(moved, self.p))
            self.assertGreater(
                report["wcn"]["power_mean_before"], report["wcn"]["power_mean_after"]
            )
        cfg.update(methods=["wcn", "equipotential"], blend_weights=[1, 1])
        moved, _, report = relocate(self.p, self.t, self.r, None, cfg)
        self.assertEqual(report["moved_nodes"], 1)
        self.assertTrue(np.array_equal(self.p[:4], moved[:4]))
        cfg["wcn"] = {"min_dihedral_deg": 0.01, "max_dihedral_deg": 179}
        frozen, _, report = relocate(self.p, self.t, self.r, None, cfg)
        np.testing.assert_array_equal(self.p, frozen)
        self.assertEqual(report["wcn"]["selected_input_tets"], 0)
        with self.assertRaisesRegex(ValueError, "locked"):
            verify_geometry(self.p, moved, self.t, self.r, None, cfg)

    def test_wcn_validation(self):
        for spec in (
            {"power": 0},
            {"metric": np.diag([1.0, 1.0, 0.0]).tolist()},
            {"metric": [[1, 0, 1], [0, 1, 0], [0, 0, 1]]},
            {"min_dihedral_deg": 90, "max_dihedral_deg": 30},
        ):
            with self.assertRaises(ValueError):
                settings({"objective": "wcn", "wcn": spec})
        for spec in (
            {"methods": ["wcn"]},
            {"blend_weights": [1]},
            {"methods": ["volume"], "blend_weights": [-1]},
        ):
            with self.assertRaises(ValueError):
                settings(spec)

    def test_guarded_methods_on_star(self):
        for objective in ("condition", "skewness"):
            self.assertAlmostEqual(shape(self.p, np.arange(4)[None], objective)[0], 1.0)
            for method in ("volume", "circumcenter", "laplacian", "gradient"):
                cfg = dict(methods=[method], objective=objective, target=0.9, max_edge_fraction=0.1)
                moved, _, report = relocate(self.p, self.t, self.r, None, cfg)
                np.testing.assert_array_equal(moved[:4], self.p[:4])
                scores = report["shape_score"]
                self.assertGreater(scores["min_after"], scores["min_before"])
                self.assertLess(np.linalg.norm(moved[4] - self.p[4]), 0.06)
                with self.assertRaisesRegex(ValueError, "displacement"):
                    verify_geometry(
                        self.p, moved, self.t, self.r, None, dict(cfg, max_edge_fraction=0.0001)
                    )

    def test_freeze_and_settings(self):
        for cfg in (
            {"methods": []},
            {"methods": ["volume"] * 2},
            {"objective": "other"},
            {"max_edge_fraction": 2},
            {"freeze_edge_ratio": 0.1},
        ):
            with self.assertRaises(ValueError):
                settings(cfg)
        moved, _, _ = relocate(self.p, self.t, self.r, None, {"freeze_edge_ratio": 1.1})
        np.testing.assert_array_equal(self.p, moved)

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy")
    def test_local_recovery_and_infeasible_locks(self):
        self.p[-1, 2] = -0.05
        q, report = untangle(self.p, self.t, self.r, {})
        self.assertEqual(report["initial_invalid"], 1)
        np.testing.assert_allclose(q[-1], self.p[:4].mean(axis=0))
        np.testing.assert_array_equal(q[:4], self.p[:4])
        self.assertEqual(self.p[-1, 2], -0.05)
        self.r[-1] = 20
        with self.assertRaisesRegex(ValueError, "unresolved"):
            untangle(self.p, self.t, self.r, {})

    @unittest.skipUnless(find_spec("scipy"), "requires scipy")
    def test_untangle_before_recipe_analysis(self):
        from eonmesh.quality import _OUTWARD

        self.p[4, 2] = -0.05
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(
                root / "input.npz",
                format=1,
                points=self.p,
                cells=self.t,
                regions=self.r,
                exterior_faces=_OUTWARD,
                exterior_tags=[1, 2, 3, 3],
            )
            cfg = dict(
                version=1, units="mm", geometry=dict(type="tet_mesh", path="input.npz", untangle={})
            )
            path = root / "recipe.json"
            path.write_text(json.dumps(cfg))
            out = root / "mesh"
            self.assertEqual(build(path, out), check(out))
            report = json.loads((out / "manifest.json").read_text())["untangle"]
            self.assertEqual(report["initial_invalid"], 1)
            self.assertEqual(report["moved_nodes"], 1)

    def test_recipe_replay(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "smooth-fsi.json"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result"
            self.assertEqual(build(path, out), check(out))
            report = json.loads((out / "repair.json").read_text())
            self.assertGreater(report["accepted_moves"], 0)
            self.assertGreaterEqual(
                report["shape_score"]["min_after"], report["shape_score"]["min_before"] - 1.0e-12
            )
