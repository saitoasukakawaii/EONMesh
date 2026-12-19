"""Native constrained fill, local flips and optional layer sliver repair."""

import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from eonmesh import bundle, cad_plan, delaunay, layer_opt
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.viewer import EXAMPLES

try:
    import _eonmesh_spr as native
except ImportError:
    native = None

HAS_CAD = all(find_spec(k) for k in ("gmsh", "igl", "scipy"))


class NativeSettings(unittest.TestCase):
    def test_invalid_constraints(self):
        for spec in [
            {"radius_edge": 0.9},
            {"steiner_limit": True},
            {"remesh": {"passes": 13}},
            {"remesh": {"radius": 3}},
            {"remesh": {"regions": [10, 10]}},
            {"remesh": {"regions": [14]}},
            {"remesh": {"max_points": -1}},
            {"remesh": {"passes": 0, "max_points": 10}},
        ]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                delaunay.settings({"native_delaunay": spec})
        for invalid in [
            {"optimize_netgen": True},
            {"refinement_balls": [{}]},
            {"algorithm": "frontal"},
        ]:
            with self.assertRaises(ValueError):
                cad_plan.validate(dict(invalid, type="cad", native_delaunay={}, size=1))
        cfg = load_json(EXAMPLES / "column-fsi.json")
        for bad in [
            dict(sliver_passes=2),
            dict(sliver_passes=9, backend="native"),
            dict(sliver_passes=1, max_tilt_deg=0, backend="native"),
        ]:
            with self.assertRaises(ValueError):
                layer_opt.settings(dict(cfg, layer_opt=bad))

    def test_no_silent_fallback(self):
        from eonmesh import _native

        with (
            patch.dict(sys.modules, {"_eonmesh_spr": None}),
            self.assertRaisesRegex(ImportError, "TETGEN"),
        ):
            _native.preflight({"geometry": {"native_delaunay": {}}})


@unittest.skipUnless(hasattr(native, "remesh"), "requires native remesh")
class EdgeStars(unittest.TestCase):
    def test_domain_and_cell_constraints(self):
        x = np.array([[0.0, 0, -1], [0, 0, 1], [1, 0, 0], [-0.5, 0.866, 0], [-0.5, -0.866, 0]])
        t = np.array([[0, 1, 2, 3], [0, 1, 3, 4], [0, 1, 4, 2]])
        x = np.vstack((x, x + [4, 0, 0]))
        t = np.vstack((t, t + 5))
        r = np.repeat([10, 20], 3)
        a = analyze(x, t, r)
        u, labels, n, _, _, y, *_ = native.remesh(x, t, r, np.zeros_like(r), 10, 2, 1, 0)
        self.assertEqual(n, 1)
        np.testing.assert_array_equal(u[labels == 20], t[r == 20])
        np.testing.assert_array_equal(x, y)
        b = analyze(y, u, labels)
        np.testing.assert_array_equal(np.sort(a.faces, axis=1), np.sort(b.faces, axis=1))
        locked = np.zeros_like(r)
        locked[1] = 1
        np.testing.assert_array_equal(t, native.remesh(x, t, r, locked, 10, 3, 1)[0])
        for bad in [locked[:-1], locked + 1]:
            with self.assertRaises(ValueError):
                native.remesh(x, t, r, bad, 10, 3, 1)

    def test_off_center_repair_and_budget(self):
        # Fixed cospherical shell with a sliver that survives edge flips.
        x = np.random.default_rng(1).normal(size=(8, 3))
        x /= np.linalg.norm(x, axis=1)[:, None]
        t = np.array(
            [
                [1, 3, 2, 6],
                [1, 0, 3, 5],
                [3, 1, 5, 6],
                [1, 4, 0, 5],
                [1, 7, 0, 2],
                [1, 4, 5, 6],
                [7, 1, 0, 3],
                [7, 1, 3, 2],
            ]
        )
        r = np.full(len(t), 10)
        a = analyze(x, t, r)
        for limit in (0, 1):
            u, labels, down, _, up, y, added, delta = native.remesh(
                x, t, r, np.zeros_like(r), 10, 2, 0.5, limit
            )
            b = analyze(y, u, labels)
            self.assertEqual(added, limit)
            self.assertEqual(len(y), len(x) + added)
            self.assertEqual(len(u), len(t) - down + up + delta)
            np.testing.assert_array_equal(y[: len(x)], x)
            np.testing.assert_array_equal(np.sort(a.faces, axis=1), np.sort(b.faces, axis=1))
            self.assertAlmostEqual(a.volumes.sum(), b.volumes.sum())
            self.assertGreaterEqual(b.mean_ratio.min(), a.mean_ratio.min())

    def test_free_node_and_star_lock(self):
        corners = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        x = np.vstack((corners, [0.1, 0.21, 0.23]))
        t = np.array([[4, 1, 2, 3], [4, 0, 3, 2], [4, 0, 1, 3], [4, 0, 2, 1]])
        r = np.full(4, 20)
        a = analyze(x, t, r)
        for lock in (0, 1):
            u, labels, _, _, _, y, *_ = native.remesh(
                x, t, r, np.array([lock, 0, 0, 0]), 20, 1, 0.01, 0, 3
            )
            b = analyze(y, u, labels)
            np.testing.assert_array_equal(y[:4], corners)
            if lock:
                np.testing.assert_array_equal(y, x)
            else:
                self.assertGreater(b.mean_ratio.mean(), a.mean_ratio.mean())


@unittest.skipUnless(hasattr(native, "delaunay"), "build EONMESH_TETGEN_SOURCE")
class ConstrainedFill(unittest.TestCase):
    def test_two_domains_share_one_triangle(self):
        x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]])
        f = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]])
        common = np.array([[0, 1, 2]])
        g = {"native_delaunay": {"remesh": {"regions": [10], "center": [0, 0, 0], "radius": 0.1}}}
        report = {}
        y, t, r = delaunay.fill(
            x, f, np.where(f == 3, 4, f), {"Mesh.MeshSizeMax": 2}, common, g, report
        )
        np.testing.assert_array_equal(y, x)
        a = analyze(y, t, r)
        np.testing.assert_array_equal(np.sort(a.faces[a.neighbors >= 0], axis=1), common)
        delaunay.verify(report, g, r, None)
        report["native_delaunay"][0]["inserted"] = 100
        with self.assertRaises(ValueError):
            delaunay.verify(report, g, r, None)
        for bad in [f, np.vstack((f, f[0])), np.vstack((f, common)) - 1]:
            with self.assertRaises(ValueError):
                native.delaunay(x[:4], bad, 10, 2, 1, 10)

    @unittest.skipUnless(HAS_CAD, "requires reverse extras")
    def test_layered_roundtrip(self):
        cfg = load_json(EXAMPLES / "column-fsi.json")
        g = cfg["geometry"]
        g["path"] = str(EXAMPLES / g["path"])
        del g["target_tetrahedra"]
        g["native_delaunay"] = {"remesh": {"max_points": 12, "relax_passes": 2}}
        cfg["layer_opt"].update(backend="native", sliver_passes=2)
        cfg["spr"]["backend"] = "native"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            path.write_text(json.dumps(cfg))
            out = Path(tmp) / "result"
            with patch("eonmesh.cad_layers._fill", side_effect=AssertionError):
                bundle.build(path, out)
            self.assertEqual(len(load_json(out / "cad_plan.json")["native_delaunay"]), 2)
            with patch.dict(sys.modules, {"_eonmesh_spr": None}):
                bundle.check(out)


if __name__ == "__main__":
    unittest.main()
