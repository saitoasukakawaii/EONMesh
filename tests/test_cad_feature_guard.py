"""CORE-05B: CAD slip preserves discrete features and source physical tags."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh import cad_slip
from eonmesh.cad_feature_guard import audit, source_features
from eonmesh.quality import analyze


def fixture():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                       [.16, .45, 0.], [.5, .5, 1.]])
    cells = np.array([[4, 0, 1, 5], [4, 1, 2, 5], [4, 2, 3, 5], [4, 3, 0, 5]])
    r = np.full(4, 10, dtype=np.int64)
    a = analyze(points, cells, r)
    tags = np.full(len(a.faces), 3, dtype=np.int64)
    return points, cells, r, a, tags


def plane(face, point):
    if face != 5:
        raise ValueError("unknown patch")
    q = np.asarray(point).copy()
    q[2] = 0.
    if not (0 < q[0] < 1 and 0 < q[1] < 1):
        raise ValueError("outside trimmed plane")
    return q, np.array([0., 0., 1.])


def cfg():
    return {"surfaces": [5], "feature_guard": {"sharp_angle_deg": 30., "corner_angle_deg": 30.}}


class CADFeatureGuardTests(unittest.TestCase):
    def test_planar_motion_remains_eligible_and_preserves_sharp_edges(self):
        x, t, r, a, tags = fixture()
        f = source_features(x, a, tags, cfg()["feature_guard"])
        self.assertIn(0, f["protected_nodes"])
        self.assertNotIn(4, f["protected_nodes"])
        q, after, receipt = cad_slip.relocate(x, t, r, {4: 5}, plane, cfg(),
                                              scale=1., physical_tags=tags)
        self.assertGreater(after.mean_ratio.min(), a.mean_ratio.min())
        self.assertGreater(q[4, 0], x[4, 0])
        np.testing.assert_array_equal(q[f["protected_nodes"]], x[f["protected_nodes"]])
        self.assertEqual(receipt["feature_guard"]["new_sharp_edges"], 0)
        self.assertEqual(receipt["feature_guard"]["locked_candidates"], 0)

    def test_physical_tag_seam_locks_otherwise_movable_vertex(self):
        x, t, r, a, tags = fixture()
        bottom = np.flatnonzero(np.all(x[a.faces, 2] == 0., axis=1))
        tags[bottom[0]] = 101
        f = source_features(x, a, tags, cfg()["feature_guard"])
        self.assertIn(4, f["protected_nodes"])
        # Do not call even the CAD projector for a locked candidate.
        def forbidden(*args):
            raise AssertionError("locked candidate reached projector")
        q, _, receipt = cad_slip.relocate(x, t, r, {4: 5}, forbidden, cfg(),
                                           scale=1., physical_tags=tags)
        np.testing.assert_array_equal(q, x)
        self.assertEqual(receipt["eligible_nodes"], 0)
        self.assertEqual(receipt["feature_guard"]["locked_candidates"], 1)
        self.assertGreater(receipt["feature_guard"]["source_seam_edges"], 0)

    def test_new_sharp_edge_and_locked_coordinate_rejected(self):
        x, _, _, a, tags = fixture()
        bad = x.copy()
        bad[0, 0] += .01
        with self.assertRaisesRegex(ValueError, "protected feature node"):
            audit(x, bad, a, tags, cfg()["feature_guard"], [4])
        bad = x.copy()
        bad[4, 2] = .3
        with self.assertRaisesRegex(ValueError, "new sharp edge"):
            audit(x, bad, a, tags, {"sharp_angle_deg": 15.}, [4])

    def test_snapshot_and_independent_receipt_tampering(self):
        x, t, r, _, tags = fixture()
        q, _, receipt = cad_slip.relocate(x, t, r, {4: 5}, plane, cfg(),
                                           scale=1., physical_tags=tags)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = {"before": x, "classification": np.array([0, 0, 0, 0, 5, 0]),
                        "receipt": receipt, "feature_tags": tags}
            cad_slip.write(root, evidence, t, r)
            cad_slip.verify(root, q, t, r, cfg(), physical_tags=tags)
            forged_tags = tags.copy()
            forged_tags[0] = 101
            with self.assertRaisesRegex(ValueError, "source boundary identity or tags"):
                cad_slip.verify(root, q, t, r, cfg(), physical_tags=forged_tags)
            file = root/cad_slip.REPORT
            bad = json.loads(file.read_text())
            bad["feature_guard"]["protected_nodes"] += 1
            file.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "feature_guard receipt"):
                cad_slip.verify(root, q, t, r, cfg(), physical_tags=tags)

    def test_optional_policy_rejects_missing_tags_and_invalid_angles(self):
        x, t, r, _, _ = fixture()
        with self.assertRaisesRegex(ValueError, "requires physical boundary tags"):
            cad_slip.relocate(x, t, r, {4: 5}, plane, cfg(), scale=1.)
        for bad in ({"sharp_angle_deg": 180}, {"corner_angle_deg": 0},
                    {"sharp_angle_deg": True}, {"unknown": 1}, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cad_slip.settings({"surfaces": [5], "feature_guard": bad})
        # Legacy callers need no feature tags or snapshot format changes.
        _, _, receipt = cad_slip.relocate(x, t, r, {4: 5}, plane,
                                          {"surfaces": [5]}, scale=1.)
        self.assertNotIn("feature_guard", receipt)


if __name__ == "__main__":
    unittest.main()
