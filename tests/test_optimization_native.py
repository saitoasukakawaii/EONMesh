"""C++20 optimization parity. The analytic FSI fixture requires no CAD backend."""

import json
import sys
import unittest
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import bundle, cad_patches, layer_opt, layer_opt_audit, spr, spr_metric
from eonmesh.config import load_json
from eonmesh.quality import _OUTWARD, analyze
from eonmesh.viewer import EXAMPLES


def shells():
    wall = np.array(
        [
            [1.2, 0.11, 0],
            [-1.12, 0, 0.12],
            [0.15, 0.92, 0.08],
            [0.07, -1, 0],
            [0.03, 0, 1.27],
            [0.05, 0.1, -0.9],
        ]
    )
    faces = np.array(list(product([0, 1], [2, 3], [4, 5])))
    inward = np.linalg.det(wall[faces]) < 0
    faces[inward, :2] = faces[inward, 1::-1]
    axis = wall / np.linalg.norm(wall, axis=1, keepdims=True)
    x = np.vstack((wall, wall - 0.18 * axis, wall * 1.32, [0.0, 0.0, 0.0], wall - 0.08 * axis))
    base = np.arange(6)

    def band(start, end):
        return cad_patches.band(
            faces, np.empty((0, 2), int), base + start, base + end, np.ones(6, int)
        )[0]

    t = np.vstack(
        (band(12, 0), np.column_stack((np.full(8, 18), faces + 6)), band(0, 19), band(19, 6))
    )
    layers = np.repeat([-1, 0, 1, 2], [24, 8, 24, 24])
    regions = np.where(layers < 0, 20, 10)
    a = analyze(x, t, regions)
    field = np.tile(np.diag([1.1, 1.25, 1.0]), (len(x), 1, 1))
    g = dict(type="cad", boundary_layer=dict(first_height=0.08, layers=2, growth=1.25))
    cfg = dict(geometry=g, layer_opt=dict(passes=3, max_tilt_deg=6.0))
    plan = cad_patches.plan(
        wall, a.faces[a.neighbors >= 0], np.ones(8, int), cad_patches.profiles(g)
    )
    columns = layer_opt.columns(x, t, layers, a, plan, layer_opt.settings(cfg))
    return x, t, regions, layers, a, field, columns, layer_opt.settings(cfg)


HAS_NATIVE = find_spec("_eonmesh_spr") is not None
HAS_CAD = all(find_spec(k) for k in ("gmsh", "igl", "scipy"))


class TestBackendContract(unittest.TestCase):
    def test_preflight_and_old_settings(self):
        cfg = load_json(EXAMPLES / "column-fsi.json")
        self.assertNotIn("backend", layer_opt.settings(cfg))
        cfg["layer_opt"]["backend"] = "invalid"
        with self.assertRaisesRegex(ValueError, "backend"):
            layer_opt.settings(cfg)
        cfg["layer_opt"]["backend"] = "native"
        cfg["geometry"]["path"] = str(EXAMPLES / cfg["geometry"]["path"])
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"_eonmesh_spr": None}):
            recipe = Path(tmp) / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            with patch.object(
                bundle, "_generate", side_effect=AssertionError("CAD should not run")
            ):
                with self.assertRaisesRegex(ImportError, "_eonmesh_spr.columns"):
                    bundle.build(recipe, Path(tmp) / "out")


@unittest.skipUnless(HAS_NATIVE, "build _eonmesh_spr with optimization support")
class TestColumnBackend(unittest.TestCase):
    def test_native_smooth_only(self):
        x = np.vstack((np.zeros(3), np.eye(3), [0.06, 0.21, 0.34]))
        cells = np.column_stack((np.full(4, 4), _OUTWARD))
        r = np.full(4, 10)
        field = np.tile(np.diag([2.0, 3.0, 1.0]), (5, 1, 1))
        a = analyze(x, cells, r)
        cfg = dict(reconnect=False, target=1.0, passes=3)
        ref = spr.improve(x, cells, r, a, None, field, cfg)
        with patch.object(spr, "smooth", side_effect=AssertionError("Python fallback")):
            y, t, history = spr.improve(x, cells, r, a, None, field, dict(cfg, backend="native"))
        self.assertEqual(history, ref[2])
        self.assertGreater(history[0]["moves"], 0)
        np.testing.assert_allclose(y, ref[0], rtol=0, atol=1e-13)
        np.testing.assert_array_equal(x[:4], y[:4])
        np.testing.assert_array_equal(cells, t)
        y, _, _ = spr.improve(
            x, cells, r, a, np.array([1, 0, 0, 0]), field, dict(cfg, backend="native")
        )
        np.testing.assert_array_equal(y, x)

    def test_combined_motion_reorder_only_and_budget(self):
        x, t, r, layer, a, m, c, p = shells()
        for settings in (
            {},
            {"max_tilt_deg": 0},
            {"reconnect": False, "max_tilt_deg": 4},
            {"max_columns": 2},
        ):
            with self.subTest(settings=settings):
                options = {**p, **settings}
                py = layer_opt.improve(x, t, layer, a, m, c, options, regions=r)
                with patch.object(
                    layer_opt, "_reference_index", side_effect=AssertionError("Python indexing")
                ):
                    y, u, order, steps = layer_opt.improve(
                        x, t, layer, a, m, c, dict(options, backend="native"), regions=r
                    )
                self.assertEqual(py[3], steps)
                np.testing.assert_array_equal(py[2], order)
                np.testing.assert_allclose(py[0], y, atol=1e-13, rtol=0)
                np.testing.assert_array_equal(py[1], u)
                np.testing.assert_array_equal(x[:6], y[:6])
                np.testing.assert_array_equal(t[layer <= 0], u[layer <= 0])
                self.assertEqual(bool((t != u).any()), options["reconnect"])
                self.assertEqual(bool((x != y).any()), bool(options["max_tilt_deg"]))
                np.testing.assert_allclose(np.linalg.norm(y[19:] - y[:6], axis=1), 0.08)
                np.testing.assert_allclose(np.linalg.norm(y[6:12] - y[19:], axis=1), 0.10)
                b = analyze(y, u, r)
                np.testing.assert_array_equal(np.sort(a.faces, axis=1), np.sort(b.faces, axis=1))

    def test_global_quality_rollback(self):
        x, t, r, layer, a, m, c, p = shells()

        def report(z):
            return layer_opt_audit._summary(
                z, t, layer, analyze(z, t, r), spr_metric.quality(z, t, m), c, p
            )

        cfg = dict(p, reconnect=False)
        trial = layer_opt.improve(x, t, layer, a, m, c, cfg, regions=r)[0]
        self.assertFalse(layer_opt_audit._safe(report(x), report(trial)))
        y, u, order, _ = layer_opt.improve(
            x, t, layer, a, m, c, dict(cfg, backend="native"), regions=r
        )
        np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(u, t)
        np.testing.assert_array_equal(order, c.active)

    def test_invalid_raw_arrays(self):
        import _eonmesh_spr as impl

        x, t, r, layer, a, m, c, p = shells()
        arrays = dict(
            points=x,
            cells=t,
            regions=r,
            metric=m.reshape(-1, 9),
            layer=layer,
            root=c.roots,
            station=c.station,
            work=c.active,
            passes=1,
            max_tilt_deg=5.0,
            target=0.2,
            reconnect=True,
        )
        invalid = c.station.copy()
        invalid[-1] = np.iinfo(np.int64).max
        for bad in [
            dict(root=c.roots[1:]),
            dict(station=invalid),
            dict(layer=np.zeros_like(layer)),
            dict(work=np.array([0, 0])),
            dict(work=np.array([1000])),
            dict(root=np.full_like(c.roots, -1)),
            dict(metric=-arrays["metric"]),
            dict(target=np.nan),
            dict(max_tilt_deg=13),
            dict(regions=np.full_like(r, 10)),
            dict(cells=t - 1),
        ]:
            with self.assertRaises(ValueError):
                impl.columns(**{**arrays, **bad})
        with self.assertRaises(ValueError):
            impl.optimize(
                x,
                t,
                r,
                arrays["metric"],
                np.zeros_like(layer),
                np.zeros(len(x) - 1, int),
                10,
                8,
                20,
                0.7,
                1,
                False,
                True,
            )

    @unittest.skipUnless(HAS_CAD, "requires CAD extras")
    def test_cad_and_independent_readback(self):
        cfg = load_json(EXAMPLES / "column-fsi.json")
        cfg["geometry"]["path"] = str(EXAMPLES / cfg["geometry"]["path"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, options in [
                ("both", dict(patches=[1, 2], sliver_passes=2)),
                ("subset", dict(patches=[2], max_tilt_deg=0)),
            ]:
                cfg["layer_opt"] = dict(options, backend="native")
                if name == "both":
                    cfg["spr"]["backend"] = "native"
                else:
                    del cfg["spr"]
                recipe = root / (name + ".json")
                recipe.write_text(json.dumps(cfg))
                out = root / name
                bundle.build(recipe, out)
                report = load_json(out / "layer_opt.json")
                old, new = [meshio.read(out / f) for f in ("layer_before.vtu", "volume.vtu")]
                self.assertEqual(report["settings"]["backend"], "native")
                if name == "subset":
                    mask = old.cell_data["LayerPatchID"][0] != 2
                    np.testing.assert_array_equal(old.points, new.points)
                    np.testing.assert_array_equal(old.cells[0].data[mask], new.cells[0].data[mask])
                else:
                    self.assertGreater(report["moved_columns"], 0)
                    self.assertGreater(report["changed_tetrahedra"], 0)
                with patch.dict(sys.modules, {"_eonmesh_spr": None}):
                    bundle.check(out)


if __name__ == "__main__":
    unittest.main()
