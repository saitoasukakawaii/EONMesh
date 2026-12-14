"""Geometric regression tests for the CORE-05 through CORE-12 increments."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import meshio
import numpy as np

from eonmesh.angular_quality import mesh_report, report
from eonmesh.cavity_schedule import schedule
from eonmesh.layer_columns import audit_columns, reconstruct_columns
from eonmesh.pyramid_quality import pyramid5_metrics
from eonmesh.surface_features import classify
from eonmesh.tet10_quality import EDGE_ORDER, jacobian_audit


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        self.f = np.array([[0, 1, 2], [0, 2, 3]])

    def test_planar_patch_and_seam(self):
        out = classify(self.p, self.f, [3, 3])
        self.assertEqual(len(out["open_edges"]), 4)
        self.assertEqual(len(out["sharp_edges"]), 0)
        self.assertEqual(len(out["seam_edges"]), 0)
        np.testing.assert_array_equal(out["corner_nodes"], np.arange(4))
        seam = classify(self.p, self.f, [3, 4])
        np.testing.assert_array_equal(seam["seam_edges"], [[0, 2]])
        self.assertEqual(len(seam["feature_edges"]), 5)

    def test_fold_and_bad_orientation(self):
        p = self.p.copy()
        p[3, 2] = 1.
        np.testing.assert_array_equal(classify(p, self.f, [3, 3])["sharp_edges"], [[0, 2]])
        f = self.f.copy()
        f[1] = f[1, ::-1]
        with self.assertRaisesRegex(ValueError, "orientation"):
            classify(p, f, [3, 3])
        with self.assertRaises(ValueError):
            classify(p, np.vstack((self.f, self.f[0])), [3, 3, 3])


class LayerColumnTests(unittest.TestCase):
    def setUp(self):
        base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        self.p = np.vstack([base+[0., 0., z] for z in (1., 1/3, 0.)])
        self.w = np.array([[0, 1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8]])

    def test_exact_columns_and_growth(self):
        col = reconstruct_columns(self.w, len(self.p), 2)
        np.testing.assert_array_equal(col, [[6, 3, 0], [7, 4, 1], [8, 5, 2]])
        r = audit_columns(self.p, self.w, layers=2, growth=2., thickness=1.)
        self.assertEqual(r["columns"], 3)
        self.assertLess(r["max_relative_step_error"], 1e-12)
        self.assertFalse(r["collision_checked"])

    def test_reject_bent_column_and_branch(self):
        q = self.p.copy()
        q[3, 0] += .01
        with self.assertRaisesRegex(ValueError, "straightness"):
            audit_columns(q, self.w, layers=2, growth=2.)
        with self.assertRaisesRegex(ValueError, "thickness differs"):
            audit_columns(self.p, self.w, layers=2, growth=2., thickness=.9)
        w = np.vstack((self.w, [0, 1, 2, 6, 7, 8]))
        with self.assertRaisesRegex(ValueError, "branched"):
            reconstruct_columns(w, len(self.p), 2)


class MixedAndHighOrderTests(unittest.TestCase):
    def test_pyramid_volume_and_inversion(self):
        p = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                      [.5, .5, 3.]])
        r = pyramid5_metrics(p, [[0, 1, 2, 3, 4]])
        np.testing.assert_allclose(r["volume"], [1.], rtol=1e-14)
        self.assertGreater(r["min_reduced_scaled_jacobian"][0], 0.)
        with self.assertRaisesRegex(ValueError, "Jacobian"):
            pyramid5_metrics(p, [[0, 3, 2, 1, 4]])
        p[4, 2] = -1.
        with self.assertRaises(ValueError):
            pyramid5_metrics(p, [[0, 1, 2, 3, 4]])

    def test_tet10_affine_and_curved_positive(self):
        corner = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        p = np.vstack([corner, [(corner[i]+corner[j])/2 for i, j in EDGE_ORDER]])
        c = np.arange(10)[None]
        for scale in (1., 1e-90, 1e90):
            r = jacobian_audit(scale*p, c)
            self.assertTrue(r["all_positive"])
            np.testing.assert_allclose(r["min_bernstein_scaled"], [1.], rtol=1e-12)
        p[4, 2] += .03
        self.assertTrue(jacobian_audit(p, c)["all_positive"])

    def test_tet10_nonpositive_and_unresolved_are_distinct(self):
        corner = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        p = np.vstack([corner, [(corner[i]+corner[j])/2 for i, j in EDGE_ORDER]])
        c = np.arange(10)[None]
        skinny = p.copy()
        skinny[:, 2] *= 1e-12
        r = jacobian_audit(skinny, c)
        self.assertEqual(r["unresolved"], 1)
        self.assertEqual(r["sampled_nonpositive"], 0)
        p[4] = [-.5, 0., 0.]
        r = jacobian_audit(p, c)
        self.assertFalse(r["all_positive"])
        self.assertEqual(r["sampled_nonpositive"], 1)


class ScheduleTests(unittest.TestCase):
    def test_global_node_conflicts_across_ranks(self):
        rows = [[10, 11], [11, 12], [20, 21], [10, 22]]
        r = schedule(rows, priority=[3, 2, 1, 0], owners=[0, 1, 1, 2])
        self.assertEqual(r["round_count"], 2)
        self.assertEqual(r["rounds"], [[0, 2], [1, 3]])
        self.assertEqual(r["owners_per_round"], [[0, 1], [1, 2]])
        self.assertEqual(schedule(rows, priority=[3, 2, 1, 0], owners=[0, 1, 1, 2]), r)
        with self.assertRaisesRegex(ValueError, "budget"):
            schedule(rows, max_rounds=1)
        with self.assertRaises(ValueError):
            schedule([[1, 1]])


class AngleReportTests(unittest.TestCase):
    def test_region_and_anatomy_labels(self):
        p = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        q = p.copy()
        q[3, 2] = 1e-4
        x = np.vstack((p, q+[3., 0., 0.]))
        t = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
        r = report(x, t, [10, 10], [1, 2], limit=1)
        self.assertEqual(r["total"]["below_threshold"], 1)
        self.assertEqual(r["anatomy"]["2"]["below_threshold"], 1)
        self.assertEqual(r["region_anatomy"]["10"]["1"]["below_threshold"], 0)
        self.assertEqual(r["total"]["worst_cells"][0]["cell_id"], 1)
        m = meshio.Mesh(x, [("tetra", t)],
                        cell_data={"RegionID": [np.array([10, 10])],
                                   "AnatomyID": [np.array([1, 2])]})
        self.assertEqual(mesh_report(m, limit=1), r)
        json.dumps(r, allow_nan=False)

    def test_cli_on_verified_tet_bundle(self):
        from eonmesh.bundle import build
        from eonmesh.cli import main

        source = Path(__file__).resolve().parents[1]/"examples"/"tube-fsi.json"
        cfg = json.loads(source.read_text())
        cfg["geometry"].update(sectors=8, radial_layers=2, axial_size=5)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            recipe = p/"recipe.json"
            recipe.write_text(json.dumps(cfg))
            out = p/"mesh"
            build(recipe, out)
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["angle-check", str(out), "--threshold", "20", "--limit", "2"]), 0)
            r = json.loads(stdout.getvalue())
            self.assertEqual(r["threshold_deg"], 20.)
            self.assertEqual(set(r["regions"]), {"10", "20"})
            self.assertFalse(r["tet4_companion"])


if __name__ == "__main__":
    unittest.main()
