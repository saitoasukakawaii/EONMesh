"""Analytic wall integrals with different diagonals and nonuniform sample times."""

import os
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import fsi_study, study_wall
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.schema import load_json
from eonmesh.wall_difference import WallCycle, compare


class WallParameters(unittest.TestCase):
    def test_settings_and_outlet_gauge(self):
        for bad in (
            {"theta": 0},
            {"theta": 2},
            {"quantity": "pressure_drop_Pa"},
            {"max_pairs": True},
            {"comparison": "first"},
            {"missing": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                study_wall.settings(bad)
        x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 3.0, 0.0]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        p = np.array([0.0, 3.0, 0.0, 9.0])
        for offset in (0.0, 1e9):
            result = study_wall._relative_pressure(x, p + offset, faces, np.arange(4))
            # The face averages are one and three with area ratio one to three.
            np.testing.assert_allclose(result.ravel(), p - 2.5)


@unittest.skipUnless(find_spec("igl"), "requires libigl contact checks")
class WallComparison(unittest.TestCase):
    def setUp(self):
        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        t = np.array([0.0, 0.2, 1.0])
        d = t[:, None, None] * p
        self.a = WallCycle(
            p,
            np.array([[0, 1, 2], [0, 2, 3]]),
            np.array([1.0, 3.0]),
            np.array([0.1, 0.4]),
            np.ones(2, dtype=bool),
            t,
            d,
            d[:, :, :1],
        )
        self.b = replace(
            self.a,
            faces=np.array([[0, 1, 3], [1, 2, 3]]),
            tawss=self.a.tawss[::-1],
            pressure=d[:, :, :1] * 0,
            displacement=d * 0,
        )

    def test_same_mean_with_nonzero_local_error_and_linear_history(self):
        xyz, fields, report = compare(self.a, self.b)
        self.assertEqual(xyz.shape, (4, 3, 3))
        self.assertEqual(report["candidate_pairs"], 4)
        self.assertFalse(report["same_wall_partition"])
        permuted = replace(self.a, faces=self.a.faces[::-1, [1, 2, 0]])
        self.assertTrue(compare(self.a, permuted)[2]["same_wall_partition"])
        np.testing.assert_allclose(fields["area_m2"], 0.25)
        metrics = report["quantities"]
        shear = metrics["TAWSS_Pa"]
        self.assertAlmostEqual(shear["signed_mean"], 0)
        self.assertAlmostEqual(shear["mean_absolute"], 1)
        self.assertAlmostEqual(shear["rms"], np.sqrt(2))
        self.assertAlmostEqual(shear["maximum"], 2)
        # Integral of t²(x²+y²) on the unit space-time box equals 2/9.
        self.assertAlmostEqual(metrics["displacement_m"]["rms"], np.sqrt(2) / 3)
        self.assertAlmostEqual(metrics["displacement_m"]["maximum"], np.sqrt(2))
        self.assertAlmostEqual(metrics["outlet_relative_pressure_Pa"]["rms"], 1 / 3)
        reverse = compare(self.b, self.a)[2]["quantities"]
        for name in metrics:
            self.assertAlmostEqual(metrics[name]["rms"], reverse[name]["rms"])

    def test_partial_or_empty_common_osi_support(self):
        a = replace(
            self.a,
            tawss=np.array([1.0, 0.0]),
            osi=np.array([0.1, np.nan]),
            defined=np.array([True, False]),
        )
        b = replace(a, faces=self.b.faces, osi=np.array([0.4, np.nan]))
        _, fields, data = compare(a, b)
        summary = data["quantities"]["OSI"]
        self.assertAlmostEqual(summary["valid_area_fraction"], 0.25)
        self.assertAlmostEqual(summary["signed_mean"], -0.3)
        args = (fields, np.array([[0, 1], [2, 3]]), 4, a, b)
        self.assertIsNone(study_wall._indicator(*args, study_wall.settings({"quantity": "OSI"}))[0])
        b = replace(b, faces=a.faces, tawss=b.tawss[::-1], defined=b.defined[::-1], osi=b.osi[::-1])
        metric = compare(a, b)[2]["quantities"]["OSI"]
        self.assertEqual(metric["valid_area_fraction"], 0)
        self.assertIsNone(metric["rms"])
        self.assertIsNone(metric["signed_mean"])

    def test_bulk_marking_hits_both_domains_and_ignores_roundoff(self):
        _, fields, _ = compare(self.a, self.b)
        parents = np.array([[5, 2], [4, 1]])
        err, report = study_wall._indicator(
            fields, parents, 6, self.a, self.b, study_wall.settings({})
        )
        np.testing.assert_array_equal(np.flatnonzero(err > 1), [2, 5])
        self.assertEqual(report["marked_faces"], 1)
        self.assertEqual(report["squared_difference_fraction"], 0.5)
        geometry = dict(type="surface", boundary_layer=dict(layers=2))
        for axis in ("normal", "tangential"):
            target, data = study_wall._target(axis, geometry, err, fields, parents)
            self.assertEqual(target, "adapt-prisms")
            np.testing.assert_array_equal(data[axis], [2.0, 1.0])
        self.assertEqual(
            study_wall._target("core", geometry, err, fields, parents), ("diagnostic", None)
        )
        same = replace(self.b, pressure=self.a.pressure, displacement=self.a.displacement)
        _, fields, _ = compare(self.a, same)
        cfg = study_wall.settings({"quantity": "displacement_m"})
        self.assertIsNone(study_wall._indicator(fields, parents, 6, self.a, same, cfg)[0])

    def test_reject_different_times_surfaces_normals_or_support(self):
        for bad in (
            replace(self.b, time=self.b.time + 0.2),
            replace(self.b, time=self.b.time[::-1]),
            replace(self.b, points=self.b.points + [0.0, 0.0, 1.0e-4]),
            replace(self.b, faces=self.b.faces[:, ::-1]),
            replace(self.b, defined=~self.b.defined),
            replace(self.b, osi=np.array([0.3, np.nan])),
            replace(self.b, displacement=self.b.displacement[:-1]),
        ):
            with self.assertRaises(ValueError):
                compare(self.a, bad)
        with self.assertRaisesRegex(ValueError, "budget"):
            compare(self.a, self.b, max_pairs=3)

    def test_strip_clipping_retains_only_representable_triangles(self):
        def strip(n):
            x = np.repeat(np.linspace(0.0, 0.04, n + 1), 2)
            y = np.tile([0.0, 0.007], n + 1)
            p = np.column_stack([x, y, y * 0.471])
            f = np.vstack([np.array([[0, 2, 3], [0, 3, 1]]) + 2 * k for k in range(n)])
            q = np.ones(len(f))
            d = self.a.time[:, None, None] * p
            return WallCycle(p, f, q, q / 2, q > 0, self.a.time, d, d[:, :, :1])

        xyz, _, data = compare(strip(25), strip(40))
        a, b, c = xyz.transpose(1, 0, 2)
        self.assertTrue((np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0).all())
        self.assertLess(data["max_face_coverage_error"], 1e-11)
        self.assertLess(data["quantities"]["displacement_m"]["rms"], 1e-15)

    @unittest.skipUnless(os.environ.get("EONMESH_STUDY_SOLVER"), "requires EONSim")
    def test_end_to_end_and_rehashed_indicator(self):
        spec = load_json(Path(__file__).resolve().parents[1] / "examples" / "fsi-study.json")
        spec["families"] = {"tangential": [10, 8, 6]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, out = root / "study", root / "wall"
            _write_json(root / "plan.json", spec)
            fsi_study.run(root / "plan.json", source, os.environ["EONMESH_STUDY_SOLVER"])
            with patch.object(fsi_study, "_solve", side_effect=AssertionError("solver rerun")):
                actual = study_wall.export(source, {"comparison": "finest"}, out)
                self.assertEqual(study_wall.verify(source, out), actual)
            rows = actual["families"]["tangential"]["pairs"]
            self.assertEqual([r["fine_run"] for r in rows], [rows[0]["fine_run"]] * 2)
            self.assertEqual(rows[0]["indicator"]["target"], "subdivide-tet")
            html = out / "index.html"
            original = html.read_bytes()
            self.assertNotIn(b"__WALL_DATA__", original)
            self.assertNotIn(b"https://", original)
            html.write_bytes(original + b" ")
            actual["sha256"][html.name] = _hash(html)
            _write_json(out / study_wall.RECEIPT, actual)
            with self.assertRaisesRegex(ValueError, "view differs"):
                study_wall.verify(source, out)
            html.write_bytes(original)
            actual["sha256"][html.name] = _hash(html)
            name = rows[0]["indicator"]["file"]
            with np.load(out / name, allow_pickle=False) as z:
                error = z["error"]
            error[0] += 1
            np.savez_compressed(out / name, error=error)
            actual["sha256"][name] = _hash(out / name)
            _write_json(out / study_wall.RECEIPT, actual)
            with self.assertRaisesRegex(ValueError, "arrays differ"):
                study_wall.verify(source, out)
