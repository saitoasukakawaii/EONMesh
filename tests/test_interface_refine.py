"""Regression coverage for constrained FSI movement, power weights and evidence."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import _native, bundle, interface_cad, layer_opt
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.viewer import EXAMPLES

from tests.test_optimization_native import HAS_CAD, HAS_NATIVE, shells


def recipe():
    cfg = load_json(EXAMPLES / "column-fsi.json")
    cfg["geometry"]["path"] = str(EXAMPLES / cfg["geometry"]["path"])
    cfg["layer_opt"].update(backend="native", interface=dict(max_slide=0.045, weight_limit=0.7))
    return cfg


class InterfacePolicy(unittest.TestCase):
    def test_validation(self):
        cfg = recipe()
        self.assertTrue(layer_opt.settings(cfg)["interface"]["joint"])
        for k, v in [
            ("passes", True),
            ("passes", 0),
            ("passes", 9),
            ("max_slide", -1),
            ("weight_limit", 1.1),
            ("max_slide", np.nan),
            ("joint", 0),
            ("unknown", 1),
        ]:
            cfg = recipe()
            cfg["layer_opt"]["interface"][k] = v
            with self.subTest(key=k, value=v), self.assertRaises(ValueError):
                layer_opt.settings(cfg)
        for key, value in [("backend", "python"), ("reconnect", False)]:
            cfg = recipe()
            cfg["layer_opt"][key] = value
            with self.assertRaises(ValueError):
                layer_opt.settings(cfg)
        cfg = recipe()
        cfg["spr"]["ratio"] = 1
        with self.assertRaises(ValueError):
            layer_opt.settings(cfg)

    def test_multiface_junctions_are_fixed(self):
        wall = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
        self.assertEqual(
            interface_cad.features(wall, np.array([1, 2, 3]), [0, 1, 2]), {1: [1], 2: [1, 2]}
        )

    @unittest.skipUnless(HAS_CAD, "requires CAD extras")
    def test_reproject_face_and_seam(self):
        from eonmesh import cad

        with cad._model(Path(recipe()["geometry"]["path"]), 0.001, {}) as model:
            face = next(t for _, t in model.getEntities(2))
            edge = abs(model.getBoundary([(2, face)], oriented=False)[0][1])
            faces = list(map(int, model.getAdjacencies(1, edge)[0][:2]))
            self.assertEqual(len(faces), 2)
            uv = np.mean(model.getParametrizationBounds(1, edge), axis=0)
            point = model.getValue(1, edge, uv)
            points = np.array([point]) * 0.001
            ids, targets = interface_cad.candidates(model, points, 0.001, {0: faces}, 0.02, 1.0e-5)
            self.assertTrue(len(ids))
            sample = dict(root=0, faces=faces, point_m=targets[0].tolist())
            report = interface_cad.check_projection(model, points, [sample], 0.001)
            self.assertEqual(report["on_curve"], 1)
            sample["point_m"] = [100.0, 100.0, 100.0]
            with self.assertRaises(ValueError):
                interface_cad.check_projection(model, points, [sample], 0.001)


@unittest.skipUnless(HAS_NATIVE, "requires the optimization extension")
class InterfaceBackend(unittest.TestCase):
    def test_operators_and_limits(self):
        x, t, r, layer, a, field, c, _ = shells()
        ids = np.repeat(c.active, 6)
        targets = x[ids] + np.tile(np.vstack([np.eye(3), -np.eye(3)]) * 0.03, (6, 1))

        def run(weight=0.0, joint=True, start=c.active, limit=0.04, work=c.eligible):
            return _native.kernel("refine_interface")(
                x,
                t,
                r,
                _native._tensors(x, field),
                layer,
                c.roots,
                c.station,
                work,
                start,
                ids,
                targets,
                0.3,
                limit,
                weight,
                4,
                joint,
            )

        for weight, joint in [(0.0, True), (0.9, False)]:
            y, u, order, weights, slides, cavities, exudations = run(weight, joint)
            self.assertTrue(slides)
            self.assertEqual(bool(cavities), joint)
            self.assertEqual(bool(exudations), bool(weight))
            self.assertEqual(bool(np.any(weights > 0)), bool(weight))
            np.testing.assert_array_equal(np.sort(order), c.active)
            np.testing.assert_array_equal(u[layer <= 0], t[layer <= 0])
            columns = c.station >= 0
            delta = y - x
            np.testing.assert_allclose(delta[columns], delta[c.roots[columns]], atol=1.0e-14)
            self.assertFalse(np.any((a.mean_ratio >= 0.3) & (analyze(y, u, r).mean_ratio < 0.3)))
            for i in c.active:
                self.assertTrue(
                    np.array_equal(x[i], y[i]) or np.any(np.all(targets[ids == i] == y[i], axis=1))
                )
        for kw in [
            dict(limit=0.001),
            dict(work=c.eligible[1:]),
            dict(start=c.active[::-1]),
            dict(weight=-1),
        ]:
            with self.assertRaises(ValueError):
                run(**kw)

    @unittest.skipUnless(HAS_CAD, "requires CAD extras")
    def test_offline_audit_and_tampering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "recipe.json"
            out = root / "output"
            path.write_text(json.dumps(recipe()))
            bundle.build(path, out)
            with patch.dict(sys.modules, {"_eonmesh_spr": None, "gmsh": None}):
                bundle.check(out)
                report = load_json(out / "interface.json")
                before = meshio.read(out / "interface_before.vtu")
                after = meshio.read(out / "volume.vtu")
                self.assertEqual(report["new_below_target_slots"], 0)
                self.assertLess(report["max_first_height_change_m"], 1.0e-13)
                self.assertEqual(before.points.shape, after.points.shape)
                report["actions"]["exudations"] = -1
                (out / "interface.json").write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    bundle.check(out)
