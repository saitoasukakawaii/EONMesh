import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh.voxel_hex import export, generate


class VoxelTests(unittest.TestCase):
    def test_rotation_and_shared_interface(self):
        rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        mesh, faces, report = generate([[[10, 20]]], [0.1, 0.2, 0.3], [3, 4, 5], rotation)
        self.assertEqual(report["points"], 12)
        self.assertEqual(report["interface_quads"], 1)
        self.assertEqual(report["exterior_quads"], 10)
        self.assertAlmostEqual(report["volume_mm3"], 0.012)
        a, b = mesh.cells[0].data
        np.testing.assert_allclose(mesh.points[a].mean(axis=0) * 1000, [3, 4, 5])
        np.testing.assert_allclose(mesh.points[b].mean(axis=0) * 1000, [3, 4.1, 5])
        interface = faces.cell_data["OtherRegion"][0] == 20
        quad = faces.cells[0].data[interface][0]
        ids = faces.point_data["VolumePointID"][quad]
        np.testing.assert_array_equal(np.sort(ids), np.intersect1d(a, b))
        p = faces.points[quad]
        self.assertGreater(np.cross(p[1] - p[0], p[2] - p[0]) @ rotation[:, 0], 0)

    def test_invalid_contacts(self):
        for lab in ([[[1, 0], [0, 1]]], [[[1, 2], [2, 1]]], [[[1, 0], [0, 0]], [[0, 0], [0, 1]]]):
            with self.assertRaisesRegex(ValueError, "non-manifold"):
                generate(lab, [1] * 3, [0] * 3, np.eye(3))
        with self.assertRaises(ValueError):
            generate([[[1]]], [1] * 3, [0] * 3, -np.eye(3))

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(
                root / "image.npz",
                labels_zyx=np.ones((2, 3, 4), dtype=np.uint8),
                spacing_mm=[1, 1, 2],
                origin_mm=[0, 0, 0],
                direction=np.eye(3),
            )
            r = export(root / "image.npz", root / "mesh")
            self.assertEqual(r["hex8"], 24)
            self.assertEqual(r["exterior_quads"], 52)
            self.assertEqual(r["internal_same_label_faces"], 46)
