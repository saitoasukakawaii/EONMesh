import json
import unittest

import numpy as np

from eonmesh.quality import analyze

POINTS = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -2.0]]
)
TETS = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])


class QualityTests(unittest.TestCase):
    def test_regular_tetrahedron(self):
        points = [
            [0, 0, 0],
            [1, 0, 0],
            [0.5, np.sqrt(3) / 2, 0],
            [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)],
        ]
        result = analyze(points, TETS[:1], [7], min_mean_ratio=1)
        self.assertAlmostEqual(result.volumes[0], np.sqrt(2) / 12)
        self.assertEqual(result.mean_ratio[0], 1.0)
        self.assertEqual(result.report["exterior_faces"], 4)

    def test_orientation_and_region_order(self):
        for regions in ([8, 2], [2, 8]):
            with self.subTest(regions=regions):
                result = analyze(POINTS, TETS, regions)
                self.assertEqual(result.report["exterior_faces"], 6)
                self.assertEqual(result.report["interface_faces"], 1)
                shared = result.neighbors >= 0
                self.assertEqual(set(result.faces[shared][0]), {0, 1, 2})
                self.assertEqual(regions[result.owners[shared][0]], 2)
                self.assertEqual(regions[result.neighbors[shared][0]], 8)
                centers = POINTS[TETS].mean(axis=1)
                for f, owner, neighbor in zip(result.faces, result.owners, result.neighbors):
                    a, b, c = POINTS[f]
                    normal = np.cross(b - a, c - a)
                    self.assertLess(normal @ (centers[owner] - a), 0)
                    if neighbor >= 0:
                        self.assertGreater(normal @ (centers[neighbor] - a), 0)
                    else:
                        self.assertEqual(neighbor, -1)

    def test_report_and_scale_invariance(self):
        result = analyze(POINTS, TETS, [4, 5])
        report = json.loads(json.dumps(result.report, allow_nan=False))
        self.assertEqual(report["points"], 5)
        self.assertEqual(report["tetrahedra"], 2)
        self.assertAlmostEqual(report["volume"]["sum"], 0.5)
        self.assertAlmostEqual(report["regions"]["4"]["volume"]["max"], 1 / 6)
        self.assertAlmostEqual(report["regions"]["5"]["volume"]["min"], 1 / 3)
        self.assertAlmostEqual(result.mean_ratio[0], 12 * (0.5 ** (2 / 3)) / 9)
        scaled = analyze(POINTS * 1e-8, TETS, [4, 5])
        np.testing.assert_allclose(result.mean_ratio, scaled.mean_ratio)
        np.testing.assert_allclose(result.volumes, scaled.volumes * 1e24)

    def test_same_region_omits_shared_face(self):
        result = analyze(POINTS, TETS, [1, 1])
        self.assertEqual(len(result.faces), 6)
        self.assertTrue((result.neighbors == -1).all())
        self.assertFalse(any(set(f) == {0, 1, 2} for f in result.faces))

    def test_threshold(self):
        with self.assertRaisesRegex(ValueError, "below min_mean_ratio"):
            analyze(POINTS, TETS, [1, 2], min_mean_ratio=0.95)
        for bad in (1.1, -1, np.inf, np.nan, None, True, "0.1"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "min_mean_ratio"):
                analyze(POINTS, TETS, [1, 2], min_mean_ratio=bad)

    def test_malformed_mesh(self):
        modified = POINTS.copy()
        modified[3] = [1, 1, 0]
        duplicate = POINTS.copy()
        duplicate[3] = POINTS[4]
        for message, points, tets, regions in [
            ("points", POINTS[:, :2], TETS, [1, 2]),
            ("finite", POINTS + np.nan, TETS, [1, 2]),
            ("tets", POINTS, TETS[:0], []),
            ("tets", POINTS, TETS.astype(float), [1, 2]),
            ("regions", POINTS, TETS, [1]),
            ("regions", POINTS, TETS, [1, 0]),
            ("regions", POINTS, TETS, [1.0, 2.0]),
            ("out of range", POINTS, TETS - 1, [1, 2]),
            ("out of range", POINTS, TETS + 1, [1, 2]),
            ("repeated", POINTS[:4], [[0, 1, 1, 3]], [1]),
            ("duplicate tetrahedron", POINTS[:4], [[0, 1, 2, 3], [2, 1, 3, 0]], [1, 2]),
            ("duplicate point", duplicate, TETS, [1, 2]),
            ("orphan", POINTS, TETS[:1], [1]),
            ("degenerate", modified, TETS, [1, 2]),
            ("inverted", POINTS, TETS[:, [0, 2, 1, 3]], [1, 2]),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                analyze(points, tets, regions)

    def test_nonmanifold_and_overlapping_cells(self):
        points = np.vstack((POINTS, [0, 0, 3]))
        tets = np.vstack((TETS, [0, 1, 2, 5]))
        with self.assertRaisesRegex(ValueError, "non-manifold"):
            analyze(points, tets, [1, 2, 3])
        points = POINTS.copy()
        points[4] *= -1
        with self.assertRaisesRegex(ValueError, "orientation"):
            analyze(points, [[0, 1, 2, 3], [0, 1, 2, 4]], [1, 1])


if __name__ == "__main__":
    unittest.main()
