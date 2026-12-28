import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import adaptive_tet10 as order
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.curved_wcn import objective
from eonmesh.partition import _load
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.tet10_subdivision import audit_recursive
from eonmesh.tet_smoothing import wcn_settings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class SelectiveTests(unittest.TestCase):
    def test_gradient_weighted_and_shared(self):
        p = np.array(
            [[0.0, 0.0, 0.0], [2.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        )
        t = np.array([[0, 1, 2, 3], [1, 0, 2, 4]])
        u, idx, _ = order._edges(p, t)
        ten = np.column_stack((t, idx + len(p)))
        z = np.vstack((p, p[u].mean(axis=1)))
        z[5, 1] += 0.1
        w = wcn_settings(
            dict(metric=[[2.0, 0.03, 0.0], [0.03, 1.0, 0.0], [0.0, 0.0, 3.0]], power=5.0)
        )
        _, _, g = objective(z, ten, w, gradient=True)
        np.testing.assert_allclose(g.sum(axis=0), np.zeros(3), atol=2e-14)
        for d in np.random.default_rng(17).normal(size=(4, *z.shape)):
            h = 1e-6
            fd = (objective(z + h * d, ten, w)[0] - objective(z - h * d, ten, w)[0]) / (2 * h)
            self.assertAlmostEqual(fd, (g * d).sum(), places=7)

    def test_transition_and_material_matching(self):
        p = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        )
        t = np.array([[0, 1, 2, 3], [1, 0, 2, 4]])
        for region in (10, 20):
            r = np.array([10, region])
            a = analyze(p, t, r)
            tags = np.full(len(a.faces), 3)
            args = (p, t, r, tags, [[1, 3]], [[0.53, 0.01, 0.5]])
            mesh, skin, c, report = order.elevate(*args, {"max_chord_error_m": 0.01})
            self.assertEqual(report["tet10"], 1 if region == 10 else 2)
            self.assertTrue(
                audit_recursive(mesh.points, mesh.cells_dict["tetra10"])["all_positive"]
            )
            self.assertEqual(len(c["slaves"]), 3 if region == 10 else 0)
            if region == 20:
                self.assertEqual(set(skin.cells_dict), {"triangle6"})
                self.assertEqual(np.count_nonzero(skin.cell_data["OtherSideID"][0] == 13), 1)
            other = order.elevate(*args, {"max_chord_error_m": 0.1})[-1]
            self.assertEqual(other["tet10"], 0)
            self.assertIsNone(other["wcn"])
            with self.assertRaisesRegex(ValueError, "nonpositive"):
                order.elevate(*args[:-1], [[0.0, 0.0, -1.0]], {"max_chord_error_m": 0})
            with self.assertRaisesRegex(ValueError, "duplicate"):
                order.elevate(
                    *args[:-2], [[1, 3], [3, 1]], [[0, 0, 0]] * 2, {"max_chord_error_m": 0}
                )

    @unittest.skipUnless(find_spec("scipy"), "requires scipy sparse")
    def test_tube_projection_transfer_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "tube"
            dest = Path(tmp) / "result"
            build(EXAMPLES / "regrid-tube.json", src)
            cfg = load_json(EXAMPLES / "adaptive-order.json")
            result = order.export(src, cfg, dest)
            self.assertEqual(result, order.verify(src, dest))
            self.assertGreater(result["tet4"], 0)
            self.assertGreater(result["tet10"], 0)
            self.assertGreater(result["min_scaled_det_lower_bound"], 0.0)
            self.assertLess(
                result["final_max_sampled_error_m"], result["initial_max_sampled_error_m"] / 20
            )
            self.assertLess(result["wcn"]["after"], result["wcn"]["before"])
            v = meshio.read(dest / "volume.vtu")
            with np.load(dest / "constraints.npz") as z:
                constraints = dict(z)
            free, P = order.prolongation(len(v.points), constraints)
            self.assertLess(len(free), len(v.points))
            np.testing.assert_allclose(P @ v.points[free], v.points, atol=1e-17)
            f = np.random.default_rng(124).normal(size=v.points.shape)
            self.assertAlmostEqual(((P.T @ f) * v.points[free]).sum(), (v.points * f).sum())
            x, t, r, a, labels, _ = _load(src)
            e, y, ref = order._tube_targets(
                x, a, labels, 0.001, load_json(src / "recipe.json")["geometry"]
            )
            with self.assertRaisesRegex(ValueError, "surface error"):
                order.elevate(
                    x, t, r, labels, e, y, dict(cfg, max_surface_error_m=1e-9), reference=ref
                )
            constraints["weights"][0, 1] = 0.6
            with self.assertRaisesRegex(ValueError, "constraints"):
                order.prolongation(len(v.points), constraints)
            np.savez(dest / "constraints.npz", **constraints)
            result["sha256"]["constraints.npz"] = _hash(dest / "constraints.npz")
            _write_json(dest / "order.json", result)
            with self.assertRaisesRegex(ValueError, "constraints differ"):
                order.verify(src, dest)
