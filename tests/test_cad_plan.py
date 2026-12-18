"""Geodesic patches, virtual CAD seams, size fields and total Tet4 budgets."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import cad_plan, cad_virtual
from eonmesh.bundle import _hash, build, check
from eonmesh.config import load_json
from eonmesh.topology import audit_bundle
from eonmesh.viewer import EXAMPLES

HAS_CAD = all(find_spec(x) for x in ["igl", "scipy", "gmsh"])


def square_fan(z=0.0):
    p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, z], [0.5, 0.5, -1.0]])
    t = np.array([[i, (i + 1) % 4, c] for c in (4, 5) for i in range(4)])
    return p, t, np.array([3] * 4 + [14] * 4), np.array([1, 2, 2, 1] + [3] * 4)


class TestPlan(unittest.TestCase):
    def test_seam_slab_physical_anchors_and_provenance(self):
        options = dict(virtual_topology=dict(deviation=0.01))
        h = np.full(6, 1.5)
        (points, tri, tags, _), fans = cad_virtual.merge(square_fan(), options, h)
        self.assertEqual(len(fans), 1)
        self.assertEqual(fans[0][2], [1, 2])
        self.assertEqual(len(tri), 6)
        self.assertEqual(int((tags == 3).sum()), 2)
        self.assertNotIn(4, tri)
        self.assertTrue(np.array_equal(points, square_fan()[0]))
        for variation in [square_fan(0.035), square_fan()]:
            if variation[0][4, 2] == 0:
                variation[2][0] = 11
            self.assertFalse(cad_virtual.merge(variation, options, h)[1])
        options["virtual_topology"]["protect"] = [1]
        self.assertFalse(cad_virtual.merge(square_fan(), options, h)[1])

    def test_validation(self):
        for args in [
            {"target_tetrahedra": True},
            {"target_tetrahedra": {"count": 4, "max_attempts": 0}},
            {"target_tetrahedra": {"count": 4, "min_size": 2}},
            {"target_tetrahedra": {"count": 4, "tolerance": 1}},
            {"auto_size": {"min_size": 1.0}},
            {"auto_size": {"min_size": 0.3, "gradation": -1}},
            {"virtual_topology": {"deviation": 0.1, "protect": [3, 3]}},
            {"virtual_topology": {"deviation": 0.1}, "algorithm": "frontal"},
            {"auto_size": {"min_size": 0.4}, "surface_slip": {}},
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                cad_plan.validate(dict(type="cad", size=1.0, **args))

    def test_bounded_retry_includes_layer_cost(self):
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        tri = np.array([[1, 2, 3], [0, 2, 1], [0, 3, 2], [0, 1, 3]])
        cfg = dict(size=1.0, target_tetrahedra=dict(count=100, tolerance=0.01, min_size=0.01))
        log = {}

        def fill(p, core, solid, opts, balls, common):
            return p, np.empty((115 if backend.call_count == 1 else 90, 4)), None

        with patch("eonmesh.cad_layers._fill", side_effect=fill) as backend:
            cad_plan.fill(points, tri, tri, {}, [], tri[:0], cfg, 10, log)
            self.assertEqual(backend.call_count, 2)
        rows = log["budget"]["attempts"]
        self.assertGreater(rows[1]["size"], rows[0]["size"])
        self.assertEqual([r["tetrahedra"] for r in rows], [125, 100])


@unittest.skipUnless(HAS_CAD, "requires eonmesh[reverse]")
class TestPlannedMesh(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "recipe.json"
        self.out = Path(tmp.name) / "mesh"
        self.cfg = load_json(EXAMPLES / "planned-cad-fsi.json")
        self.geom = self.cfg["geometry"]
        self.geom["path"] = str(EXAMPLES / "two-solids.brep")

    def generate(self):
        self.src.write_text(json.dumps(self.cfg))
        return build(self.src, self.out)

    def test_exact_on_folded_strip_and_separated_sheet(self):
        from eonmesh.geodesic import select

        # The ends are close across a narrow Euclidean gap and far along the strip.
        path = [(0, 0), (1, 0), (2, 0), (2, 0.1), (1, 0.1), (0, 0.1)]
        p = np.array([[x, y, z] for x, z in path for y in (0.0, 1.0)])
        f = np.array(
            [t for i in range(0, 10, 2) for t in ([i, i + 2, i + 1], [i + 1, i + 2, i + 3])]
        )
        centers = p[f].mean(1)
        allowed = np.ones(len(f), bool)
        spec = {"center": centers[0].tolist(), "radius": 1.2}
        actual = select(p, f, allowed, spec)
        self.assertTrue(actual[0] and actual[1] and actual[2])
        self.assertLess(np.linalg.norm(centers[-1] - centers[0]), 1.2)
        self.assertFalse(actual[-1])
        order = np.arange(len(f))[::-1]
        np.testing.assert_array_equal(select(p, f[order, ::-1], allowed, spec)[order], actual)
        allowed[2:4] = False
        far = select(p, f, allowed, dict(spec, radius=5.0))
        self.assertEqual(int(far.sum()), 2)
        with self.assertRaisesRegex(ValueError, "max_snap"):
            select(p, f, allowed, dict(spec, center=[99, 0, 0]))

    def test_combined_generation_and_rehashed_receipt(self):
        import gmsh

        generate = gmsh.model.mesh.generate
        dims = []

        def observe(dim):
            self.assertFalse(len(gmsh.model.mesh.getElements(3)[0]))
            dims.append(dim)
            return generate(dim)

        with patch.object(gmsh.model.mesh, "generate", side_effect=observe):
            quality = self.generate()
        self.assertEqual(quality, check(self.out))
        self.assertTrue(audit_bundle(self.out)["strict_pass"])
        self.assertEqual(dims[:2], [2, 2])
        self.assertTrue(1 <= dims.count(3) <= 3)
        receipt = load_json(self.out / "cad_plan.json")
        self.assertGreater(receipt["auto_size"]["refined_faces"], 0)
        self.assertGreater(receipt["surface_triangles"], receipt["auto_size"]["pilot_triangles"])
        self.assertEqual(receipt["budget"]["actual"], quality["tetrahedra"])
        self.assertLessEqual(abs(quality["tetrahedra"] - 15000), 1800)
        layers = load_json(self.out / "direct.json")
        self.assertEqual(receipt["budget"]["layer_tetrahedra"], layers["layer_tetrahedra"])
        self.assertEqual(len(layers["patches"]), 2)
        receipt["budget"]["actual"] += 1
        file = self.out / "cad_plan.json"
        file.write_text(json.dumps(receipt))
        manifest = load_json(self.out / "manifest.json")
        manifest["sha256"][file.name] = _hash(file)
        (self.out / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "budget"):
            check(self.out)

    def test_no_layers_and_protected_boundaries(self):
        del self.geom["boundary_layer"]
        del self.geom["target_tetrahedra"]
        quality = self.generate()
        self.assertTrue(quality["interface_nodes"] > 0)
        self.assertEqual(set(quality["patches"]), {"1", "2", "3", "11", "12", "13", "14"})
        self.assertEqual(quality, check(self.out))
        self.assertFalse((self.out / "direct.json").exists())

    def test_preflight_and_failed_budget_leave_no_output(self):
        self.geom["target_tetrahedra"] = 10
        with patch("eonmesh.cad_layers._fill", side_effect=AssertionError("unexpected 3D mesh")):
            with self.assertRaisesRegex(ValueError, "infeasible"):
                self.generate()
        self.assertFalse(self.out.exists())
        self.geom["target_tetrahedra"] = dict(
            count=50000, max_attempts=1, min_size=self.geom["size"]
        )
        with self.assertRaisesRegex(ValueError, "outside tolerance"):
            self.generate()
        self.assertFalse(self.out.exists())

    def test_geodesic_with_local_surface_size_and_rim(self):
        self.geom["boundary_layer"] = {
            "geodesic": {"center": [0.0, 1.8, 0.0], "radius": 1.1},
            "surfaces": [1],
            "first_height": 0.06,
            "layers": 2,
            "size": 0.36,
        }
        for key in cad_plan.CONTROLS:
            self.geom.pop(key)
        self.assertEqual(self.generate(), check(self.out))
        self.assertTrue(audit_bundle(self.out)["strict_pass"])
