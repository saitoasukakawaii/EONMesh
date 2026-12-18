"""Count-preserving Growing SPR, frozen-tensor quality and FSI invariants."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from eonmesh import spr, spr_audit, spr_metric
from eonmesh.bundle import _hash, build, check
from eonmesh.config import load_json
from eonmesh.quality import _OUTWARD, analyze
from eonmesh.topology import audit_bundle
from eonmesh.viewer import EXAMPLES


def cavity():
    # Eight vertices, including interior points. A single 4-4 flip cannot
    # produce the accepted five-cell change.
    x = np.array(
        [
            [-0.54, 0.53, -0.15],
            [0.86, 2.68, -0.35],
            [0.83, -0.49, 0.81],
            [0.41, 0.24, 0.72],
            [0.35, 0.54, 0.4],
            [0.06, -0.09, 0.4],
            [-1.2, 0.97, 0.73],
            [1.9, -0.46, 2.43],
        ]
    )
    t = np.array(
        [
            [1, 3, 7, 6],
            [3, 2, 7, 6],
            [4, 2, 1, 7],
            [3, 4, 1, 7],
            [4, 3, 2, 7],
            [0, 4, 2, 1],
            [0, 4, 1, 6],
            [4, 3, 1, 6],
            [4, 5, 0, 2],
            [5, 4, 3, 2],
            [3, 5, 2, 6],
            [5, 4, 0, 6],
            [4, 5, 3, 6],
        ]
    )
    return x, t, np.full(len(t), 10)


class TestGrowingSPR(unittest.TestCase):
    def test_larger_than_four_and_budget(self):
        x, t, r = cavity()
        a = analyze(x, t, r)
        settings = dict(target=1, ratio=1, smooth=False, max_seeds=1)
        field = spr_metric.tensors(x, a, settings, 1.0)
        y, u, log = spr.improve(x, t, r, a, None, field, settings)
        b = analyze(y, u, r)
        self.assertEqual(log[0]["over_four"], 1)
        self.assertGreater(log[0]["replaced"], 4)
        self.assertGreater(log[0]["searches"], 1)
        self.assertGreater(b.mean_ratio.min(), a.mean_ratio.min())
        self.assertAlmostEqual(a.volumes.sum(), b.volumes.sum())
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(spr_audit._oriented(a), spr_audit._oriented(b))
        self.assertEqual(t.shape, u.shape)
        np.testing.assert_array_equal(t, cavity()[1])
        for overrides in [dict(max_states=1), dict(regions=[20])]:
            _, v, _ = spr.improve(x, t, r, a, None, field, {**settings, **overrides})
            np.testing.assert_array_equal(v, t)

    def test_tensor_matches_transformed_metric(self):
        x, t, r = cavity()
        A = np.array([[2.0, 0.4, 0], [0, 1, 0], [0, 0, 1.5]])
        field = np.tile(A.T @ A, (len(x), 1, 1))
        values = spr_metric.quality(x, t, field)
        np.testing.assert_allclose(values, analyze(x @ A.T, t, r).mean_ratio, rtol=1e-12)
        np.testing.assert_allclose(values, spr_metric.quality(x, t, field * 3))
        self.assertFalse(np.allclose(values, analyze(x, t, r).mean_ratio))
        with self.assertRaisesRegex(ValueError, "interface"):
            spr_metric.tensors(x, analyze(x, t, r), spr.settings({}), 1.0)

    def test_interior_ascent_and_layer_lock(self):
        x = np.vstack((np.zeros(3), np.eye(3), [0.06, 0.21, 0.34]))
        t = np.column_stack((np.full(4, 4), _OUTWARD))
        r = np.full(4, 10)
        a = analyze(x, t, r)
        p = dict(target=1, reconnect=False)
        field = np.tile(np.diag([2.0, 3.0, 1.0]), (len(x), 1, 1))
        y, u, h = spr.improve(x, t, r, a, None, field, p)
        self.assertEqual(h[0]["moves"], 1)
        np.testing.assert_array_equal(y[:4], x[:4])
        np.testing.assert_array_equal(t, u)
        self.assertGreater(
            spr_metric.quality(y, t, field).min(), spr_metric.quality(x, t, field).min()
        )
        self.assertGreater(analyze(y, t, r).mean_ratio.min(), a.mean_ratio.min())
        z, _, _ = spr.improve(x, t, r, a, np.array([1, 0, 0, 0]), field, p)
        np.testing.assert_array_equal(z, x)

    def test_tet_mesh_without_cad_dependencies(self):
        x, t, r = cavity()
        a = analyze(x, t, r)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(
                root / "input.npz",
                format=1,
                points=x,
                cells=t,
                regions=r,
                exterior_faces=a.faces,
                exterior_tags=np.full(len(a.faces), 3),
            )
            cfg = dict(
                version=1,
                units="mm",
                geometry=dict(type="tet_mesh", path="input.npz"),
                spr=dict(ratio=1, smooth=False, max_seeds=1, target=1),
            )
            path = root / "case.json"
            path.write_text(json.dumps(cfg))
            build(path, root / "mesh")
            check(root / "mesh")
            data = load_json(root / "mesh" / "spr.json")
            self.assertEqual(data["sweeps"][0]["over_four"], 1)
            self.assertEqual(data["moved_nodes"], 0)
            self.assertGreater(data["changed_cells"], 4)

    def test_settings(self):
        for invalid in [
            dict(max_vertices=11),
            dict(max_states=0),
            dict(passes=True),
            dict(regions=[10, 10]),
            dict(regions=[40]),
            dict(decay=0),
            dict(target=1.1),
            dict(ratio=float("inf")),
            dict(reconnect=False, smooth=False),
            dict(bad=1),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                spr.settings(invalid)
        for cfg in [
            dict(geometry=dict(type="cad"), repair={}),
            dict(geometry=dict(type="hybrid")),
            dict(geometry=dict(type="cad", surface_slip={})),
        ]:
            with self.assertRaisesRegex(ValueError, "spr requires"):
                spr_audit.validate(dict(cfg, spr={}))

    @unittest.skipUnless(all(find_spec(x) for x in ("scipy", "gmsh", "igl")), "needs CAD extras")
    def test_cad_bundle_and_rehashed_corruption(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "case"
            build(EXAMPLES / "spr-fsi.json", path)
            self.assertTrue(audit_bundle(path)["strict_pass"])
            report = load_json(path / "spr.json")
            self.assertGreater(report["interface_nodes"], 0)
            self.assertGreater(report["moved_nodes"], 0)
            self.assertEqual(report["before"]["near_wall"], report["after"]["near_wall"])
            self.assertEqual(
                report["after"]["all"]["tetrahedra"], report["before"]["all"]["tetrahedra"]
            )
            self.assertGreater(
                report["after"]["all"]["metric_mean_ratio"]["mean"],
                report["before"]["all"]["metric_mean_ratio"]["mean"],
            )
            old = meshio.read(path / "spr_before.vtu")
            new = meshio.read(path / "volume.vtu")
            layer = old.cell_data["LayerID"][0] > 0
            self.assertTrue(layer.any())
            np.testing.assert_array_equal(old.cells[0].data[layer], new.cells[0].data[layer])
            locked = np.unique(old.cells[0].data[layer])
            np.testing.assert_array_equal(old.points[locked], new.points[locked])
            manifest = load_json(path / "manifest.json")
            for name in ["spr.json", "spr_before.vtu", "volume.vtu"]:
                f = path / name
                backup = f.read_bytes()
                if name == "spr.json":
                    report["before"]["all"]["tetrahedra"] += 1
                    f.write_text(json.dumps(report))
                else:
                    mesh = meshio.read(f)
                    if name == "spr_before.vtu":
                        mesh.cell_data["LayerID"][0][layer] = 0
                    else:
                        mesh.cell_data["MetricMeanRatio"][0][0] = 0.0
                    mesh.write(f)
                manifest["sha256"][name] = _hash(f)
                (path / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "SPR"):
                    check(path)
                f.write_bytes(backup)
                manifest["sha256"][name] = _hash(f)


if __name__ == "__main__":
    unittest.main()
