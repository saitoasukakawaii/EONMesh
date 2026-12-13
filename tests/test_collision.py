import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh.collision import check_intersections
from eonmesh.config import recipe
from eonmesh.domains import interface_pairs, label_faces, split
from eonmesh.quality import analyze
from eonmesh.surface import generate

BRANCH = Path(__file__).resolve().parents[1] / "examples" / "branch-fsi.json"


@unittest.skipUnless(find_spec("igl"), "install eonmesh[surface] for CGAL collision tests")
class CollisionTests(unittest.TestCase):
    def test_nonadjacent_crossing_overlap_or_contact(self):
        root = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
        for other in (
            [[0.2, 0.2, -1], [0.2, 0.2, 1], [2, 2, 1]],  # transverse
            [[0.2, 0.2, 0], [0.4, 0.2, 0], [0.2, 0.4, 0]],  # coplanar interior
            [[1, 1, 0], [1, 2, 0], [2, 3, 0]],  # vertex on edge
            [[2, 0, 0], [3, 0, 0], [2, 1, 0]],  # distinct IDs, identical points
        ):
            with (
                self.subTest(other=other),
                self.assertRaisesRegex(ValueError, "input: .*triangles 0 and 1"),
            ):
                check_intersections(root + other, [[0, 1, 2], [3, 4, 5]], context="input")

    def test_adjacent_overlap_and_duplicates(self):
        xyz = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, 0], [1, 1, 1], [1, 0.5, -1]]
        for second in ([2, 1, 3], [0, 4, 5], [2, 1, 0]):
            with (
                self.subTest(second=second),
                self.assertRaisesRegex(ValueError, "triangles 0 and 1"),
            ):
                check_intersections(xyz, [[0, 1, 2], second])

    def test_legal_adjacency_and_small_gap(self):
        xyz = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0], [3, 3, 0], [4, 3, 1]]
        check_intersections(xyz, [[0, 1, 2], [1, 3, 2], [3, 4, 5]])
        pair = np.vstack((xyz[:3], np.asarray(xyz[:3]) + [0, 0, 1e-15]))
        check_intersections(pair, [[0, 1, 2], [3, 4, 5]])

    def test_invalid_input_blocked_before_backend(self):
        # Top vertex 3 pierces the bottom of this topologically closed prism.
        points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.4, 0.4, -0.5], [2, 0, 2], [0, 2, 2]])
        faces = np.array(
            [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]
        )
        with tempfile.TemporaryDirectory() as tmp, patch("eonmesh.surface._tetgen") as backend:
            path = Path(tmp) / "prism.vtu"
            meshio.write_points_cells(path, points, [("triangle", faces)])
            with self.assertRaisesRegex(ValueError, "input lumen: .*triangles"):
                generate({"type": "surface", "path": path.name, "max_volume": 1}, 1, path)
            backend.assert_not_called()

    @unittest.skipUnless(find_spec("tetgen"), "install eonmesh[surface]")
    def test_bifurcation_exact_thickness_and_oversized_wall(self):
        config, path, scale, _ = recipe(BRANCH)
        geometry = config["geometry"]
        points, cells, regions, boundary = generate(geometry, scale, path)
        analysis = analyze(points, cells, regions)
        tags = label_faces(analysis, boundary)
        fluid, solid = split(points, cells, regions, analysis, tags)
        self.assertEqual(set(fluid.tags), {1, 3, 101, 102})
        self.assertEqual(set(solid.tags), {11, 12, 13, 14})
        base = np.unique(analysis.faces[analysis.neighbors >= 0])
        self.assertEqual(len(interface_pairs(fluid, solid)), len(base))
        wall = geometry["wall"]
        layers = wall["layers"]
        offsets = points[-layers * len(base) :].reshape(layers, len(base), 3) - points[base]
        for i, distance in enumerate(np.linalg.norm(offsets, axis=2), 1):
            np.testing.assert_allclose(distance, wall["thickness"] * scale * i / layers, rtol=1e-12)
        wall["thickness"] = 0.8
        with self.assertRaisesRegex(ValueError, "extruded wall: .*triangles"):
            generate(geometry, scale, path)
        self.assertEqual(wall["thickness"], 0.8)


class SurfaceOptionsTests(unittest.TestCase):
    def test_backend_options(self):
        for fields in (
            {"backend": "unsupported"},
            {"backend": "netgen", "max_volume": 1},
            {"backend": "netgen", "size": 1, "min_ratio": 2},
            {"backend": "tetgen", "size": 1},
            {"backend": "netgen", "size": 0},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                generate({"type": "surface", "path": "unused", **fields}, 1, None)

    def test_smoothing_limits(self):
        cfg, path, scale, _ = recipe(BRANCH)
        for invalid in (True, -1, 101, 0.5):
            cfg["geometry"]["wall"]["smoothing_iterations"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "smoothing"):
                generate(cfg["geometry"], scale, path)


if __name__ == "__main__":
    unittest.main()
