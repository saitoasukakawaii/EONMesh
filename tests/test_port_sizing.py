import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import port_sizing, surface, surface_size
from eonmesh.bundle import build, check
from eonmesh.schema import WALL, load_json
from eonmesh.surface_prep import _cap, _orient, prepare

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def branch():
    g = load_json(EXAMPLES / "branch-fsi.json")["geometry"]
    return prepare(EXAMPLES / g["path"], g["ports"])


def cap_rim(points, faces):
    ids, local = np.unique(faces, return_inverse=True)
    boundary = _orient(local.reshape(-1, 3), len(ids))
    return {(tuple(points[ids[i]]), tuple(points[ids[j]])) for i, j in boundary.items()}


class PortControlTests(unittest.TestCase):
    def test_port_controls(self):
        ok = {"1": 0.3, "2": 0.4, "100": 0.2}
        self.assertEqual(port_sizing.settings({"sizes": ok}), ({1: 0.3, 2: 0.4, 100: 0.2}, 500000))
        invalid = [{}, [], {1: 0.2}, {"1": 0}, {"2": True}, {"101": np.inf}, {"2": np.nan}]
        invalid.extend({key: 0.1} for key in ["", "3", "99", "01", "２", "-1", "2147483648"])
        for sizes in invalid:
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                port_sizing.settings({"sizes": sizes})
        for limit in (0, True, 1.5, 5000001):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                port_sizing.settings({"sizes": ok, "max_faces": limit})
        with self.assertRaises(ValueError):
            port_sizing.settings({"sizes": ok, "other": 1})


@unittest.skipUnless(find_spec("igl"), "requires libigl")
class PortSizingTests(unittest.TestCase):
    def test_independent_caps_preserve_wall_orientation_and_area(self):
        p, f, t = branch()
        original = p.copy(), f.copy(), t.copy()
        sizes = {"1": 0.35, "101": 0.25, "102": 0.5}
        q, g, u, report = port_sizing.refine(p, f, t, {"sizes": sizes})
        json.dumps(report, allow_nan=False)
        for supplied, before in zip((p, f, t), original):
            np.testing.assert_array_equal(supplied, before)
        np.testing.assert_array_equal(q[g[u == WALL]], p[f[t == WALL]])
        oriented = g.copy()
        self.assertFalse(_orient(oriented, len(q)))
        np.testing.assert_array_equal(oriented, g)
        stats = report["ports"]
        self.assertEqual(set(stats), set(sizes))
        for key, size in sizes.items():
            tag = int(key)
            old, new = f[t == tag], g[u == tag]
            self.assertEqual(cap_rim(p, old), cap_rim(q, new))
            self.assertEqual(stats[key]["target_size"], size)
            self.assertEqual(stats[key]["rim_vertices"], len(cap_rim(q, new)))
            self.assertEqual(stats[key]["after_triangles"], len(new))
            self.assertAlmostEqual(stats[key]["area_before"], stats[key]["area_after"])
            self.assertLessEqual(stats[key]["median_edge"], 1.2 * size)
            self.assertGreater(stats[key]["min_quality"], 0.1)
        self.assertGreater(len(g[u == 101]), 2 * len(g[u == 102]))
        self.assertLess(stats["101"]["median_edge"], 0.7 * stats["102"]["median_edge"])

    def test_coarsening_removes_old_interior_nodes_only(self):
        p, f, t, _ = port_sizing.refine(*branch(), {"sizes": {"101": 0.18, "1": 0.35}})
        q, g, u, _ = port_sizing.refine(p, f, t, {"sizes": {"101": 0.6}})
        self.assertLess(len(q), len(p))
        np.testing.assert_array_equal(np.unique(g), np.arange(len(q)))
        np.testing.assert_array_equal(q[g[u != 101]], p[f[t != 101]])
        np.testing.assert_array_equal(u[u != 101], t[t != 101])
        self.assertEqual(cap_rim(p, f[t == 101]), cap_rim(q, g[u == 101]))

    def test_sparse_and_concave_rims(self):
        for polygon in (
            [[0, 0], [1, 0], [0, 1]],
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            [[0, 0], [0.5, 0], [1, 0], [1, 0.5], [0.5, 0.5], [0.5, 1], [0, 1]],
        ):
            n = len(polygon)
            p = np.vstack((np.column_stack((polygon, np.zeros(n))), [0.2, 0.2, -1]))
            cap = _cap(np.arange(n), np.array(polygon, float))
            f = np.vstack((cap, [[(i + 1) % n, i, n] for i in range(n)]))
            t = np.array([2] * len(cap) + [WALL] * n)
            q, g, u, _ = port_sizing.refine(p, f, t, {"sizes": {"2": 0.1}})
            self.assertGreater(len(g[u == 2]), 3 * len(cap))
            self.assertEqual(cap_rim(p, cap), cap_rim(q, g[u == 2]))
            self.assertAlmostEqual(surface._areas(p, f, t)[2], surface._areas(q, g, u)[2])

    def test_rejects_invalid_ports_and_shared_budget_overruns(self):
        p, f, t = branch()
        with self.assertRaisesRegex(ValueError, "absent"):
            port_sizing.refine(p, f, t, {"sizes": {"2": 1}})
        with self.assertRaisesRegex(ValueError, "disconnected"):
            port_sizing.refine(p, f, np.where(t == 102, 101, t), {"sizes": {"101": 0.2}})
        with self.assertRaisesRegex(ValueError, "max_faces"):
            port_sizing.refine(p, f, t, {"sizes": {"1": 1e-150}})
        with self.assertRaisesRegex(ValueError, "max_faces"):
            port_sizing.refine(p, f, t, {"sizes": {"101": 0.5, "102": 0.5}, "max_faces": 32})
        bent = p.copy()
        bent[f[t == 1][0, 0]] += 0.01 * surface.normals(p, f[t == 1])[0]
        with self.assertRaisesRegex(ValueError, "non-planar"):
            port_sizing.refine(bent, f, t, {"sizes": {"1": 0.2}})

    def test_affine_rim_contraction_extends_to_all_layer_caps(self):
        p, f, t, _ = port_sizing.refine(*branch(), {"sizes": {"1": 0.25, "102": 0.3}})
        inner = p.copy()
        wall = np.unique(f[t == WALL])
        expected = 0.8 * p + [3, 2, -1]
        inner[wall] = expected[wall]
        result = port_sizing.move_interiors(p, inner, f, t)
        np.testing.assert_array_equal(result[wall], inner[wall])
        np.testing.assert_allclose(result, expected, atol=1e-10)
        np.testing.assert_allclose(port_sizing.move_interiors(p, result, f, t), result)

    @unittest.skipUnless(find_spec("tetgen"), "requires TetGen")
    def test_tetgen_preserves_sized_caps_and_volume_after_surface_sizing(self):
        p, f, t = branch()
        a, b, c = p[f.T]
        volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
        areas = surface._areas(p, f, t)
        p, f, t, _ = surface_size.refine(p, f, t, {"min_size": 0.6, "max_size": 1})
        q, g, u, _ = port_sizing.refine(p, f, t, {"sizes": {"1": 0.25, "101": 0.5}})
        output = surface._tetgen(q, g, u, {"max_volume": 0.05}, preserve_boundary=True)
        self.assertEqual(surface._boundary(*output[2:]), surface._boundary(g, u))
        surface._validate_fill(areas, volume, *output)

    @unittest.skipUnless(find_spec("tetgen"), "requires TetGen")
    def test_branch_bundle_with_and_without_inward_layers(self):
        cfg = load_json(EXAMPLES / "branch-fsi.json")
        geometry = cfg["geometry"]
        geometry["path"] = str(EXAMPLES / geometry["path"])
        geometry["port_sizing"] = {"sizes": {"1": 0.35, "101": 0.25, "102": 0.5}}
        *_, report = port_sizing.refine(*branch(), geometry["port_sizing"])
        for layers in (0, 2):
            with self.subTest(layers=layers), tempfile.TemporaryDirectory() as tmp:
                if layers:
                    geometry["boundary_layer"] = {
                        "thickness": 0.15,
                        "layers": layers,
                        "growth": 1.2,
                    }
                path, out = Path(tmp) / "recipe.json", Path(tmp) / "mesh"
                path.write_text(json.dumps(cfg), encoding="utf-8")
                result = build(path, out)
                self.assertEqual(result, check(out))
                self.assertGreater(result["mean_ratio"]["min"], 0)
                for tag, stats in report["ports"].items():
                    patch = result["patches"][tag]
                    self.assertAlmostEqual(patch["area_m2"] * 1e6, stats["area_before"])
                    # Each prism layer adds two triangles per rim edge on the annulus.
                    count = stats["after_triangles"] + 2 * layers * stats["rim_vertices"]
                    self.assertEqual(patch["triangles"], count)
