"""Refilled mixed fronts keep the locked FSI trace and separate material volumes."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import bundle, mixed_fe, quad_adaptive, quad_layers, topology
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.front_tip import _common_cap
from eonmesh.partition import _load
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.viewer import EXAMPLES
from tests.test_dual_lumen import two_channels

MESHER = all(find_spec(name) for name in ("tetgen", "scipy", "igl"))


class RefillControls(unittest.TestCase):
    def test_incompatible_and_unbounded_options(self):
        cfg = load_json(EXAMPLES / "quad-ridge.json")
        layer = cfg["boundary_layer"]
        for extra in (
            dict(insertion={}),
            dict(preserve_wall=False),
            dict(min_subquad_quality=0),
            dict(boundary_layer=dict(layer, layers=3)),
            dict(boundary_layer=dict(layer, adaptive_front={})),
            dict(
                boundary_layer=dict(
                    layer, adaptive_front=dict(split_above_deg=65, tip_angle_deg=35)
                )
            ),
            dict(max_cells=True),
            dict(tet_companion=0),
            dict(min_transition_ratio=-1),
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                quad_layers.settings(dict(cfg, **extra), True)
        for refill in (
            dict(other=4),
            dict(max_cells=0),
            dict(max_volume_m3=0),
            dict(min_layer_quality=-1),
            dict(min_mixed_tet_ratio=1),
            dict(min_core_quality=1),
            *(
                dict(tip_angles_deg=v)
                for v in ([], [0], [90], [True], [38, 38], list(range(1, 10)))
            ),
        ):
            with self.subTest(refill=refill), self.assertRaises(ValueError):
                quad_layers.settings(dict(cfg, refill=refill), False)

    def test_volume_cap_preserves_oriented_faces_recursively(self):
        points = np.vstack((np.zeros(3), np.eye(3)))
        cells = np.arange(4)[None, :]
        outer = analyze(points, cells, np.array([10]))
        with self.assertRaisesRegex(ValueError, "budget"):
            quad_adaptive._limit_volume(points, cells, 0.02, 15)
        xyz, tets, count = quad_adaptive._limit_volume(points, cells, 0.02, 16)
        info = analyze(xyz, tets, np.full(len(tets), 10))
        self.assertEqual((count, len(tets)), (5, 16))
        self.assertAlmostEqual(info.volumes.sum(), 1 / 6)
        self.assertLessEqual(info.volumes.max(), 0.02)
        self.assertEqual(set(map(tuple, outer.faces)), set(map(tuple, info.faces)))

    @unittest.skipUnless(find_spec("scipy"), "requires constrained optimization")
    def test_pairwise_caps_do_not_guarantee_a_common_direction(self):
        phi = np.deg2rad([0, 120, 240])
        theta = np.deg2rad(45)
        n = np.column_stack(
            (np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.full(3, np.cos(theta)))
        )
        threshold = np.cos(np.deg2rad(40))
        self.assertGreater((n @ n.T).min(), 2 * threshold**2 - 1)
        self.assertFalse(_common_cap(n, threshold))
        self.assertTrue(_common_cap(n, np.cos(theta)))
        # Repeating one normal moves the average outside the feasible cap.
        self.assertTrue(_common_cap(n[[0, 0, 0, 0, 1, 2]], np.cos(theta)))


@unittest.skipUnless(MESHER, "requires SciPy, TetGen and CGAL")
class RefilledLayers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        front = dict(local_limits=[dict(center=[0, 0.0005, 0.0005], radius=0.00025, layers=3)])
        self.cfg = dict(
            boundary_layer=dict(thickness=4e-5, layers=5, growth=1.15, adaptive_front=front),
            refill={},
        )

    def _check_trace(self, source):
        self.assertTrue(topology.audit_bundle(self.out / "mesh")["strict_pass"])
        p, t, r, a, tags, _ = _load(source)
        x, c, s, b, codes, _ = _load(self.out / "mesh")
        with np.load(self.out / "mixed/columns.npz") as fields:
            m = fields["source_to_output"]
            wall = fields["wall_triangles"]
            np.testing.assert_array_equal(wall, m[a.faces[tags == 3]])
            np.testing.assert_array_equal(x[wall], p[a.faces[tags == 3]])
            np.testing.assert_array_equal(x[m[t[r == 20]]], p[t[r == 20]])
            np.testing.assert_array_equal(c[s == 20], m[t[r == 20]])
            self.assertEqual(
                set(map(tuple, np.sort(wall, axis=1))),
                set(map(tuple, np.sort(b.faces[codes == 3], axis=1))),
            )
            ids = fields["prism_indices"]
            survived = np.sort(ids[ids >= 0])
            np.testing.assert_array_equal(survived, np.arange(len(fields["source_wedges"])))
        volume = meshio.read(self.out / "mixed/volume.vtu")
        diagnostics = meshio.read(self.out / "mixed/tet_quality.vtu")
        node_ids = diagnostics.point_data["GlobalNodeID"]
        tets = diagnostics.get_cells_type("tetra")
        np.testing.assert_array_equal(diagnostics.points, volume.points[node_ids])
        np.testing.assert_array_equal(node_ids[tets], volume.get_cells_type("tetra"))
        actual = analyze(diagnostics.points, tets, diagnostics.get_cell_data("RegionID", "tetra"))
        np.testing.assert_allclose(
            diagnostics.get_cell_data("MeanRatio", "tetra"), actual.mean_ratio
        )
        row = load_json(self.out / "mixed/layers.json")
        worst = row["worst_mixed_tet"]
        k = actual.mean_ratio.argmin()
        self.assertEqual(worst["cell"], diagnostics.get_cell_data("MixedCellID", "tetra")[k])
        self.assertEqual(worst["layer"], diagnostics.get_cell_data("Layer", "tetra")[k])
        np.testing.assert_allclose(worst["centroid_m"], diagnostics.points[tets[k]].mean(axis=0))
        _, _, report = mixed_fe.assemble(volume, load_json(EXAMPLES / "mixed-fe.json"))
        self.assertLess(report["flux_error"], 1e-9)
        self.assertLess(report["relative_affine_error"], 1e-9)
        self.assertEqual(report["unresolved_quadrature"], 0)

    def test_each_channel_must_meet_pair_and_layer_coverage(self):
        src = two_channels(self.root)
        with self.assertRaisesRegex(ValueError, "channel 1 quadrilateral coverage"):
            quad_layers.export(src, dict(self.cfg, pairing=dict(min_coverage=0.75)), self.out)
        self.assertFalse(self.out.exists())
        front = self.cfg["boundary_layer"]["adaptive_front"]
        front["min_full_coverage"] = 0.75
        with self.assertRaisesRegex(ValueError, "channel 1 full-layer coverage"):
            quad_layers.export(src, self.cfg, self.out)
        self.assertFalse(self.out.exists())
        front["min_full_coverage"] = 0.6
        row = quad_layers.export(src, self.cfg, self.out)
        self.assertEqual(row, quad_layers.verify(src, self.out))
        self.assertEqual(set(row["components"]), {"0", "1", "2"})
        for k in ("1", "2"):
            self.assertAlmostEqual(row["components"][k]["volume_m3"] * 1e9, 1.8)
            self.assertGreater(row["core"]["channels"][k]["tetrahedra"], 0)
        self.assertLess(row["pairing"]["by_channel"]["1"]["paired_fraction"], 0.75)
        self.assertEqual(row["pairing"]["by_channel"]["2"]["paired_fraction"], 1)
        self._check_trace(src)

    def test_stopped_corner_and_collar_replay(self):
        src = two_channels(self.root)
        cfg = dict(self.cfg, front_style="subdivide")
        row = quad_layers.export(src, cfg, self.out)
        self.assertEqual(row, quad_layers.verify(src, self.out))
        sub = row["subdivision"]
        self.assertGreater(sub["collar_stacks"], 0)
        self.assertGreater(sub["residual_stacks"], 0)
        self.assertEqual(
            sub["source_triangles"] + sub["collar_stacks"] + sub["residual_stacks"], 96
        )
        self._check_trace(src)
        file = self.out / "mixed/columns.npz"
        with np.load(file) as z:
            fields = dict(z)
        links = fields["collar_edge_nodes"]
        self.assertTrue(np.any(links >= 0))
        links[links >= 0] += 1
        np.savez_compressed(file, **fields)
        row["sha256"][file.name] = _hash(file)
        _write_json(self.out / "mixed/layers.json", row)
        with self.assertRaisesRegex(ValueError, "arrays differ"):
            quad_layers.verify(src, self.out)

    def test_limits_and_unavailable_subdivision_fail_before_publication(self):
        src = two_channels(self.root)
        for controls in (
            dict(refill=dict(max_cells=30)),
            dict(max_cells=200),
            dict(refill=dict(max_volume_m3=1e-20)),
            dict(refill=dict(min_layer_quality=0.99)),
            dict(refill=dict(min_core_quality=0.99)),
            dict(refill=dict(min_mixed_tet_ratio=0.99)),
            dict(front_style="subdivide", min_transition_ratio=0.99),
        ):
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                quad_layers.export(src, dict(self.cfg, **controls), self.out)
            self.assertFalse(self.out.exists())
        self.cfg["boundary_layer"]["adaptive_front"] = dict(counts=[1] * 64)
        with self.assertRaisesRegex(ValueError, "no complete interior stacks"):
            quad_layers.export(src, dict(self.cfg, front_style="subdivide"), self.out)
        saved = quad_layers.export(src, dict(self.cfg, tet_companion=False), self.out)
        self.assertEqual(saved["pairing"]["quad4"], 0)
        self.assertIsNone(saved["spacing"]["min_growth"])
        self.assertFalse((self.out / "mesh").exists())
        self.assertEqual(saved, quad_layers.verify(src, self.out))

    def test_y_junction_ranks_complete_trials_and_honors_the_core_volume(self):
        src = self.root / "source"
        bundle.build(EXAMPLES / "branch-fsi.json", src)
        cfg = load_json(EXAMPLES / "quad-ridge-subdivide.json")
        row = quad_layers.export(src, cfg, self.out)
        front = row["adaptive_front"]
        self.assertEqual(front["three_sector_tips"], 2)
        self.assertEqual(row["spacing"]["passing_faces"], row["spacing"]["wall_faces"])
        self.assertEqual(front["full_layer_coverage"], 1)
        trials = front["tip_trials"]
        self.assertEqual([v["tip_angle_deg"] for v in trials], cfg["refill"]["tip_angles_deg"])
        accepted = [v for v in trials if v["accepted"]]
        self.assertTrue(accepted)
        best = max(accepted, key=lambda v: min(v["min_mixed_tet_ratio"], v["min_companion_ratio"]))
        self.assertEqual(best["tip_angle_deg"], front["selected_tip_angle_deg"])
        ch = row["core"]["channels"]["1"]
        self.assertEqual(ch["above_target"], 0)
        self.assertLessEqual(
            ch["actual_max_volume_m3"], cfg["refill"]["max_volume_m3"] * (1 + 1e-12)
        )
        self.assertGreater(row["subdivision"]["collar_cells"], 0)
        self.assertGreaterEqual(row["subdivision"]["min_transition_ratio"], 0.02)
        self._check_trace(src)
