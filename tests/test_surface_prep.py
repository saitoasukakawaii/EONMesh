import json
import tempfile
import unittest
from pathlib import Path

import meshio
import numpy as np

from eonmesh.surface_prep import inspect, prepare

PORTS = [{"id": 2, "tag": 101}, {"id": 1, "tag": 1}]


def _prism(xy):
    """Open prism with alternating triangles reversed intentionally."""
    n = len(xy)
    xyz = np.vstack([np.column_stack((xy, np.full(n, z))) for z in (0.0, 2.0)])
    triangles = []
    for i in range(n):
        j = (i + 1) % n
        triangles.extend([[i, j + n, j], [i, j + n, i + n]])
    return xyz, np.array(triangles)


class SurfacePrepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.points, self.triangles = _prism([[0.0, 0], [2, 0], [2, 2], [1, 1], [0, 2]])

    def write(self, points, triangles, markers=None, ext="vtu"):
        path = self.root / ("input." + ext)
        cell_data = {} if markers is None else {"patch": [np.asarray(markers)]}
        options = {"binary": True} if ext == "stl" else {}
        meshio.write_points_cells(
            path, points, [("triangle", triangles)], cell_data=cell_data, **options
        )
        return path

    def test_concave_caps_mixed_winding_stl(self):
        path = self.write(self.points, self.triangles, ext="stl")
        report = json.loads(json.dumps(inspect(path), allow_nan=False))
        self.assertEqual(report["points"], 10)
        self.assertEqual(report["triangles"], 10)
        for i, opening in enumerate(report["openings"]):
            self.assertEqual(opening["center"], [1, 1, 2 * i])
            self.assertEqual(opening["id"], i + 1)
            self.assertTrue(opening["planar"])
            self.assertAlmostEqual(opening["area"], 3.0)
        xyz, faces, markers = prepare(path, PORTS)
        self.assertEqual(len(faces), 16)
        self.assertTrue((markers[:10] == 3).all())
        a, b, c = xyz[faces.T]
        normals = np.cross(b - a, c - a)
        self.assertAlmostEqual((a * normals).sum() / 6, 6.0)
        for tag, direction in ((1, -1), (101, 1)):
            nz = normals[markers == tag, 2]
            self.assertEqual(len(nz), 3)
            self.assertTrue((nz * direction > 0).all())
            self.assertAlmostEqual(nz.sum(), direction * 6)
        # Every oriented triangle edge has exactly one opposite.
        edges = [(x, y) for face in faces for x, y in zip(face, np.roll(face, -1))]
        self.assertEqual(len(set(edges)), len(edges))
        self.assertEqual(set(edges), {(y, x) for x, y in edges})

    def test_exact_weld_and_stable_ids(self):
        points = self.points[self.triangles[::-1]].reshape(-1, 3)
        path = self.write(points, np.arange(len(points)).reshape(-1, 3))
        self.assertEqual(inspect(path)["points"], 10)
        xyz, faces, markers = prepare(path, PORTS)
        self.assertTrue((xyz[faces[markers == 1], 2] == 0).all())
        self.assertTrue((xyz[faces[markers == 101], 2] == 2).all())

    def test_closed_face_data(self):
        xyz, faces, tags = prepare(self.write(self.points, self.triangles), PORTS)
        path = self.write(xyz, faces[:, ::-1], tags, ext="vtk")
        self.assertEqual(inspect(path)["openings"], [])
        self.assertTrue((prepare(path, [])[2] == 3).all())
        actual_xyz, actual_faces, actual_tags = prepare(path, [], "patch")
        np.testing.assert_array_equal(actual_xyz, xyz)
        np.testing.assert_array_equal(actual_tags, tags)
        np.testing.assert_array_equal(actual_faces, faces)
        with self.assertRaisesRegex(ValueError, "opening id"):
            prepare(path, PORTS)
        with self.assertRaisesRegex(ValueError, "face_data"):
            prepare(path, [], "wrong_name")
        for bad in (0, -1, 4, 99, 1.5, 2**31):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "face_data"):
                prepare(self.write(xyz, faces, np.full(len(tags), bad)), [], "patch")

    def test_source_face_remap(self):
        xyz, faces, tags = prepare(self.write(self.points, self.triangles), PORTS)
        source = np.select([tags == 1, tags == 101], [8, 9], default=0)
        path = self.write(xyz, faces, source)
        mapping = {"8": 1, "9": 101, "0": 3}
        np.testing.assert_array_equal(prepare(path, [], "patch", mapping)[2], tags)
        for bad in ({"8": 1}, {**mapping, "7": 2}, {**mapping, "9": True}):
            with self.assertRaises(ValueError):
                prepare(path, [], "patch", bad)
        with self.assertRaises(ValueError):
            prepare(path, [], None, mapping)

    def test_vtp_triangle_tags_and_rejected_quad(self):
        try:
            from vtkmodules.util.numpy_support import numpy_to_vtk
            from vtkmodules.vtkCommonCore import vtkPoints
            from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
            from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter
        except ImportError:
            self.skipTest("install eonmesh[vtp] for XML PolyData tests")

        xyz, faces, tags = prepare(self.write(self.points, self.triangles), PORTS)
        path = self.root / "lumen.vtp"
        poly = vtkPolyData()
        points = vtkPoints()
        points.SetData(numpy_to_vtk(xyz, deep=True))
        poly.SetPoints(points)
        polys = vtkCellArray()
        for row in faces.tolist():
            polys.InsertNextCell(3, row)
        poly.SetPolys(polys)
        array = numpy_to_vtk(tags, deep=True)
        array.SetName("ModelFaceID")
        poly.GetCellData().AddArray(array)
        writer = vtkXMLPolyDataWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(poly)
        self.assertEqual(writer.Write(), 1)

        self.assertEqual(inspect(path)["openings"], [])
        actual = prepare(path, [], "ModelFaceID")
        for expected, result in zip((xyz, faces, tags), actual):
            np.testing.assert_array_equal(result, expected)
        with self.assertRaisesRegex(ValueError, "face_data"):
            prepare(path, [], "unknown")
        poly.GetCellData().RemoveArray("ModelFaceID")
        quad = vtkCellArray()
        quad.InsertNextCell(4, [0, 1, 2, 3])
        poly.SetPolys(quad)
        self.assertEqual(writer.Write(), 1)
        with self.assertRaisesRegex(ValueError, "only linear triangles"):
            inspect(path)

    def test_bad_ports(self):
        path = self.write(self.points, self.triangles)
        for ports in (
            None,
            [],
            PORTS[:1],
            PORTS + [PORTS[0]],
            [PORTS[0], {"id": 2, "tag": 1}],
            [PORTS[0], {"id": 1, "tag": 101}],
            [PORTS[0], {"id": 1, "tag": 4}],
            [PORTS[0], {"id": True, "tag": 1}],
            [PORTS[0], {"id": 1, "tag": 1, "typo": True}],
        ):
            with self.subTest(ports=ports), self.assertRaises(ValueError):
                prepare(path, ports)

    def test_nonplanar_and_crossing(self):
        points = self.points.copy()
        points[-1, 2] += 0.2
        path = self.write(points, self.triangles)
        self.assertFalse(inspect(path)["openings"][1]["planar"])
        with self.assertRaisesRegex(ValueError, "non-planar"):
            prepare(path, PORTS)
        path = self.write(*_prism([[0.0, 0], [2, 2], [2, 0], [0, 2]]))
        with self.assertRaisesRegex(ValueError, "self-intersecting"):
            prepare(path, PORTS)

    def test_collinear_rim_vertices_preserved(self):
        points, tris = _prism([[0.0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [0, 2]])
        xyz, faces, tags = prepare(self.write(points, tris), PORTS)
        self.assertEqual(len(xyz), 12)
        self.assertEqual(len(faces), 20)
        self.assertEqual(np.count_nonzero(tags == 1), 4)

    def test_malformed_topology(self):
        p, f = self.points, self.triangles
        for reason, xyz, triangles in (
            ("duplicate", p, np.vstack([f, f[0, ::-1]])),
            ("disconnected", np.vstack([p, p + 10]), np.vstack([f, f + len(p)])),
            ("degenerate", p, np.vstack([f, [1, 1, 1]])),
            ("non-manifold", p, np.vstack([f, [0, 6, 4]])),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                inspect(self.write(xyz, triangles))

    def test_nonmanifold_vertex(self):
        # The two rings meet at one vertex, with no shared edge at that point.
        angles = np.arange(8) * np.pi / 4
        points, triangles = _prism(np.column_stack((np.cos(angles), np.sin(angles))))
        points[12] = points[0]
        with self.assertRaisesRegex(ValueError, "non-manifold surface vertex"):
            inspect(self.write(points, triangles))


if __name__ == "__main__":
    unittest.main()
