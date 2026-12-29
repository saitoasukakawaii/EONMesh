import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh.ale_motion import METHODS, export, frames, segment_minimum, verify
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json


class SegmentTests(unittest.TestCase):
    def test_cubic_against_polynomial_roots(self):
        rng = np.random.default_rng(29887)
        x = np.tile(np.eye(4)[:, 1:], (200, 1))
        y = x + rng.normal(size=x.shape)
        cells = np.arange(len(x)).reshape(-1, 4)
        value, time = segment_minimum(x, y, cells, np.full(len(cells), 1 / 6))
        for i, cell in enumerate(cells):
            a, b = x[cell], y[cell]

            def det(t):
                z = a + t * (b - a)
                return np.linalg.det(z[1:] - z[0])

            s = np.linspace(0, 1, 4)
            poly = np.poly1d(np.polyfit(s, [det(t) for t in s], 3))
            times = [0, 1] + [t.real for t in poly.deriv().r if t.imag == 0 and 0 < t.real < 1]
            self.assertAlmostEqual(value[i], min(map(det, times)), places=11)
            self.assertAlmostEqual(value[i], det(time[i]), places=11)


@unittest.skipUnless(find_spec("scipy"), "requires scipy")
class MotionTests(unittest.TestCase):
    def setUp(self):
        self.p = np.vstack((np.eye(4)[:, 1:], [0.25, 0.25, 0.25]))
        self.t = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
        self.r = np.full(4, 10)

    def test_affine_and_fixed_trace(self):
        for m in METHODS:
            d = np.full((2, 4, 3), 0.04)
            if m != "spring":
                d[1] += self.p[:4] * [0.2, -0.05, 0.1]
            result = list(frames(self.p, self.t, self.r, np.arange(4), d, method=m))
            np.testing.assert_allclose(result[0][1], 0.04, atol=1.0e-12)
            np.testing.assert_allclose(result[1][1][4], d[1].mean(0), atol=1.0e-12)
        with self.assertRaisesRegex(ValueError, "boundary"):
            next(frames(self.p, self.t, self.r, [4], np.zeros((1, 1, 3))))
        self.r[0] = 20
        x = next(frames(self.p, self.t, self.r, [4], np.array([[[0, 0, 0.02]]])))[0]
        np.testing.assert_array_equal(x[:4], self.p[:4])
        self.assertAlmostEqual(x[4, 2], 0.27)

    def test_mid_segment_collapse(self):
        d = self.p[None, :4] * [-2, -2, 0]
        with self.assertRaisesRegex(ValueError, "fraction 0.5"):
            next(frames(self.p, self.t, self.r, np.arange(4), d))

    def test_bundle_and_atomic_rollback(self):
        recipe = Path(__file__).resolve().parents[1] / "examples" / "smooth-fsi.json"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, motion, out = root / "mesh", root / "move.npz", root / "result"
            build(recipe, source)
            wall = meshio.read(source / "boundaries.vtu")
            idx = wall.cell_data["BoundaryID"][0] == 3
            ids = wall.point_data["VolumeNodeID"][np.unique(wall.cells[0].data[idx])] - 1
            d = np.zeros((2, len(ids), 3))
            d[0, :, 2] = 1.0e-5
            np.savez(motion, node_ids=ids, displacement_m=d)
            report = export(source, motion, out, method="elasticity")
            self.assertGreater(report["worst_swept_jacobian"], 0.8)
            moved = meshio.read(out / "frame_000001.vtu")
            np.testing.assert_array_equal(moved.point_data["Displacement_m"][ids], d[0])
            self.assertEqual(report, verify(source, motion, out))
            legacy = deepcopy(report)
            legacy["format"] = 1
            legacy["settings"] = {"method": "elasticity"}
            for item in legacy["frames"]:
                item.pop("swept_contact")
                item.pop("volume_balance")
            _write_json(out / "motion.json", legacy)
            self.assertEqual(legacy, verify(source, motion, out))
            row = report["frames"][0]
            self.assertGreater(row["swept_contact"]["candidate_pairs"], 0)
            row["swept_contact"]["candidate_pairs"] += 1
            _write_json(out / "motion.json", report)
            with self.assertRaisesRegex(ValueError, "archive mismatch"):
                verify(source, motion, out)
            row["swept_contact"]["candidate_pairs"] -= 1
            moved.cell_data["DeformationJacobian"][0][0] += 1
            moved.write(out / row["file"])
            row["sha256"] = _hash(out / row["file"])
            _write_json(out / "motion.json", report)
            with self.assertRaisesRegex(ValueError, "VTU readback"):
                verify(source, motion, out)
            with self.assertRaisesRegex(ValueError, "pair budget"):
                export(source, motion, root / "limited", swept_contact=dict(max_pairs=1))
            self.assertFalse((root / "limited").exists())
            d[1, 0, 2] = 2.0
            np.savez(motion, node_ids=ids, displacement_m=d)
            with self.assertRaises(ValueError):
                export(source, motion, root / "bad", method="spring")
            self.assertFalse((root / "bad").exists())
