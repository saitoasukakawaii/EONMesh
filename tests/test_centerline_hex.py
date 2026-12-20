"""Independent small fixtures for the centerline Hex8 path."""

import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np


@unittest.skipUnless(find_spec("scipy") and shutil.which("g++"), "hex extra and C++ compiler")
class TestCenterlineHex(unittest.TestCase):
    def setUp(self):
        from eonmesh import centerline_hex

        self.hx = centerline_hex
        points = np.array(
            [(x, y, z) for z in (0.0, 1.0, 1.2, 1.3) for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]],
            float,
        )
        cells = np.array([np.arange(8) + 4 * i for i in range(3)], np.int32)
        levels = np.array([0, 2, 1], np.int32)
        faces = [[0, 3, 2, 1], [12, 13, 14, 15]]
        for row in cells:
            for j in range(4):
                k = (j + 1) % 4
                faces.append(row[[j, k, k + 4, j + 4]])
        tags = np.array([1, 3] + [2] * 12, np.int32)
        self.args = (points, cells, levels, np.array(faces, np.int32), tags)

    def test_exact_slab_and_roundtrip(self):
        hx = self.hx
        a = hx.native_check(*self.args)
        np.testing.assert_allclose(a[:, 0], 1.0)
        for col in [1, 3, 4]:
            np.testing.assert_allclose(a[:, col], [1.0, 0.2, 0.1], atol=1.0e-12)
        report = hx.metrics(*self.args, a)
        self.assertEqual(report["layer_count"], 2)
        self.assertAlmostEqual(report["total_thickness_mm"]["median"], 0.3)
        with tempfile.TemporaryDirectory() as tmp:
            hx.export(Path(tmp), *self.args, a, [None, None])
            for left, right in zip(self.args, hx.readback(Path(tmp))):
                np.testing.assert_allclose(left, right)

    def test_reject_inverted_and_unpaired(self):
        hx = self.hx
        v, c, layers, f, m = self.args
        v[:, 0] *= -1
        with self.assertRaisesRegex(ValueError, "Nonpositive"):
            hx.metrics(*self.args, hx.native_check(*self.args))
        with self.assertRaisesRegex(ValueError, "audit failed"):
            hx.native_check(v, c, layers, f[:-1], m[:-1])

    def test_subdivision(self):
        v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        t = np.array([[0, 1, 2, 3]], np.int32)
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], np.int32)
        outer = (v - 0.25) * 1.1 + 0.25
        args = self.hx.subdivide(v, t, outer, faces, np.full(4, 3, np.int32), [0.01, 0.02])
        self.assertEqual(len(args[1]), 4 + 2 * 12)
        self.assertEqual(len(args[3]), 12)
        a = self.hx.native_check(*args)
        self.assertGreater(a[:, 4].min(), 0)
        self.assertAlmostEqual(a[:, 1].sum(), 1.1**3 / 6)

    def test_plane_area(self):
        p, c, _, faces, _ = self.args
        area = self.hx.section_area(
            p, self.hx.split_quads(faces), np.array([0.5, 0.5, 0.5]), np.array([0.0, 0.0, 1.0])
        )
        self.assertAlmostEqual(area, 1)

    @unittest.skipUnless(all(find_spec(k) for k in ("tetgen", "igl", "vtk")), "hex dependencies")
    def test_closed_vessel_end_to_end(self):
        import csv
        import json

        import meshio

        count = 32
        vertices = []
        faces = []
        for i in range(17):
            for j in range(count):
                t = 2 * np.pi * j / count
                vertices.append([4 * np.cos(t), 4 * np.sin(t), float(i)])
                if i:
                    a = (i - 1) * count + j
                    b = (i - 1) * count + (j + 1) % count
                    faces.extend([[a, b, a + count], [a + count, b, b + count]])
        for z in [0, 16]:
            first = z * count
            for radius in (3, 2, 1, 0):
                nxt = len(vertices)
                for j in range(count):
                    if radius or j == 0:
                        t = 2 * np.pi * j / count
                        vertices.append([radius * np.cos(t), radius * np.sin(t), float(z)])
                    k = (j + 1) % count
                    strip = [[first + j, first + k, nxt + (j if radius else 0)]]
                    if radius:
                        strip.append([first + k, nxt + k, nxt + j])
                    faces.extend([tri if z else tri[::-1] for tri in strip])
                first = nxt
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meshio.write(
                root / "tube.stl",
                meshio.Mesh(vertices, [("triangle", np.array(faces))]),
                binary=True,
            )
            with (root / "lines.csv").open("w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow(["curve", "x_mm", "y_mm", "z_mm", "wall_distance_mm", "port_id"])
                for z in range(17):
                    w.writerow(["main", 0, 0, z, 4, {0: 0, 16: 1}.get(z, -1)])
            with (root / "ports.csv").open("w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow(
                    [
                        "port_id",
                        "x_mm",
                        "y_mm",
                        "z_mm",
                        "outward_nx",
                        "outward_ny",
                        "outward_nz",
                        "area_mm2",
                    ]
                )
                for i in range(2):
                    w.writerow(
                        [i, 0, 0, 16 * i, 0, 0, 2 * i - 1, 8 * count * np.sin(2 * np.pi / count)]
                    )
            config = dict(
                stl="tube.stl",
                centerlines="lines.csv",
                ports="ports.csv",
                layers=3,
                macro_size_mm=1.5,
                link_size_mm=0.75,
                first_mm=0.1,
                growth=1.2,
            )
            (root / "input.json").write_text(json.dumps(config), encoding="utf8")
            result = self.hx.build(root / "input.json", root / "mesh")
            self.assertEqual(result["geometry"]["outside"], 0)
            self.assertEqual(result["geometry"]["surface_euler"], 2)
            self.assertEqual(result["layer_hex8"], 3 * result["wall_quad_count"])
            self.assertEqual(result["hex8"], self.hx.verify(root / "mesh")["hex8"])
