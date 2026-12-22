"""Surface sizing on supplied paths and extracted lumen branches."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.schema import FLUID, SOLID, WALL
from eonmesh.surface import _areas, generate
from eonmesh.surface_centerline import WallSizing
from eonmesh.surface_prep import prepare
from eonmesh.surface_size import refine, settings, targets
from eonmesh.topology import _surface

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
AUTO = all(find_spec(name) for name in ("scipy", "skimage", "vtkmodules"))
SURFACE = all(find_spec(name) for name in ("tetgen", "igl"))


def branch():
    recipe = json.loads((EXAMPLES / "branch-fsi.json").read_text(encoding="utf-8"))
    geometry = recipe["geometry"]
    geometry["surface_size"] = {
        "min_size": 0.35,
        "max_size": 0.7,
        "angle_deg": 60,
        "centerline": {"spacing": 0.1, "samples_per_diameter": 4},
    }
    return geometry


class SurfaceCenterlineTests(unittest.TestCase):
    def test_nearest_finite_segment_and_ties(self):
        paths = [
            {"points": [[0, 0, 0], [10, 0, 0]], "radii": [1, 3]},
            {"points": [[0, 4, 0], [10, 4, 0]], "radii": [1, 1]},
        ]
        cfg = {
            "min_size": 0.1,
            "max_size": 2.8,
            "centerline": {"samples_per_diameter": 2, "paths": paths},
        }
        query = np.array([[2.5, 1, 0], [5, 2, 0], [12, 1, 0], [0, 4, 0]])
        # Segment interpolation, conservative tie, end clamp, second path.
        field = WallSizing(None, None, np.array([WALL]), cfg)
        np.testing.assert_allclose(field.sample(query), [1.5, 1, 2.8, 1])
        for line in paths:
            del line["radii"]
        cfg["centerline"]["mode"] = "distance"
        field = WallSizing(None, None, np.array([WALL]), cfg)
        # No implied diagonal between the two paths, or extrapolation past x=10.
        np.testing.assert_allclose(field.sample(query), [1, 2, np.sqrt(5), 0.1])

    def test_invalid_settings(self):
        path = {"points": [[0, 0, 0], [1, 0, 0]], "radii": [1, 2]}
        for line in (
            {},
            {"spacing": 0.1, "paths": [path]},
            {"spacing": True},
            {"spacing": 0.1, "samples_per_diameter": 0.1},
            {"spacing": 0.1, "mode": "diameter"},
            {"paths": []},
            {"paths": [{**path, "points": [[0, 0, 0], [0, 0, 0]]}]},
            {"paths": [{"points": path["points"]}]},
            {"paths": [{**path, "radii": [1]}]},
            {"paths": [{**path, "radii": [1, -1]}]},
            {"paths": [{**path, "radii": [1, np.inf]}]},
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                settings(
                    {
                        "min_size": 0.2,
                        "max_size": 1,
                        "centerline": {"samples_per_diameter": 4, **line},
                    }
                )

    def assert_preserved(self, original, refined):
        before, after = _areas(*original), _areas(*refined)
        self.assertEqual(before.keys(), after.keys())
        for tag in before:
            self.assertAlmostEqual(before[tag], after[tag])
        stats = _surface(refined[1])
        for key in ("open_edges", "nonmanifold_edges", "orientation_conflicts"):
            self.assertEqual(stats[key], 0)

    def test_subdivide_at_local_radius_minimum(self):
        # Every input wall vertex lies on a rim. Only interior edge samples
        # reveal the prescribed constriction at x=2.5.
        original = prepare(EXAMPLES / "lumen.obj", [{"id": 1, "tag": 1}, {"id": 2, "tag": 2}])
        path = {"points": [[0, 0, 0], [2.5, 0, 0], [5, 0, 0]], "radii": [2, 0.5, 2]}
        cfg = {
            "min_size": 0.25,
            "max_size": 1.3,
            "angle_deg": 90,
            "gradation": 0.8,
            "centerline": {"samples_per_diameter": 3, "paths": [path]},
        }
        np.testing.assert_allclose(targets(*original, cfg), 1.3)
        # A tighter curvature limit must still win over the supplied radii.
        np.testing.assert_allclose(targets(*original, {**cfg, "angle_deg": 5}), 0.25)
        p, f, tags, h = refine(*original, cfg)
        self.assert_preserved(original, (p, f, tags))
        np.testing.assert_allclose(h[p[:, 0] == 2.5], 1 / 3)
        a, b = f[:, [0, 1, 2]].ravel(), f[:, [1, 2, 0]].ravel()
        length = np.linalg.norm(p[a] - p[b], axis=1)
        self.assertTrue(np.all(length <= np.minimum(h[a], h[b]) + 1e-12))
        self.assertTrue(np.all(np.abs(h[a] - h[b]) <= 0.8 * length + 1e-12))
        x = ((p[a, 0] + p[b, 0]) / 2)[np.repeat(tags == WALL, 3)]
        edges = length[np.repeat(tags == WALL, 3)]
        self.assertLess(np.median(edges[np.abs(x - 2.5) < 0.3]), np.median(edges[x < 0.7]))
        with self.assertRaisesRegex(ValueError, "budget"):
            refine(*original, {**cfg, "max_faces": len(original[1])})
        # The new sample at x=2.5 must also reduce the graded targets on both rims.
        _, _, _, graded = refine(*original, {**cfg, "gradation": 0.1})
        self.assertLess(graded[: len(original[0])].max(), 1.3)

    @unittest.skipUnless(AUTO, "requires centerline dependencies")
    def test_automatic_bifurcation(self):
        g = branch()
        original = prepare(EXAMPLES / g["path"], g["ports"])
        p, f, tags, h = refine(*original, g["surface_size"])
        self.assert_preserved(original, (p, f, tags))
        self.assertGreater(len(f), len(original[1]))
        self.assertGreater(np.median(h[p[:, 2] < -2]), np.median(h[p[:, 2] > 2.8]))
        self.assertTrue(np.all((0.35 <= h) & (h <= 0.7)))

    @unittest.skipUnless(AUTO and SURFACE, "requires centerline and surface dependencies")
    def test_refined_branch_with_fsi_wall(self):
        g = branch()
        g["wall"]["normal_source"] = "reference"
        p, cells, regions, boundary = generate(g, 0.001, EXAMPLES / g["path"])
        self.assertEqual(set(regions), {FLUID, SOLID})
        self.assertEqual(set(boundary.values()), {1, 101, 102, 11, 12, 14})
        a, b, c, d = p[cells.T]
        self.assertTrue(np.all(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) > 0))
