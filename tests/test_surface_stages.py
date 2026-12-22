"""Exercise interchangeable fills and the combined vascular workflow."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import cad, surface, surface_layers
from eonmesh.bundle import build, check
from eonmesh.schema import load_json
from eonmesh.topology import audit_bundle
from eonmesh.viewer import EXAMPLES

try:
    import gmsh
except (ImportError, OSError):
    gmsh = None

GMSH5 = gmsh is not None and gmsh.GMSH_API_VERSION_MAJOR >= 5
AUTO = all(find_spec(k) for k in ("skimage", "scipy", "vtkmodules"))


def config():
    recipe = load_json(EXAMPLES / "vmtk-branch-fsi.json")
    recipe["geometry"]["path"] = str(EXAMPLES / "branch.obj")
    return recipe


def parallel(g):
    return dict({k: v for k, v in g.items() if k != "max_volume"},
                backend="pdel3d", size=0.24, threads=2)


class CoreTests(unittest.TestCase):
    def test_netgen_cannot_silently_subdivide_locked_caps(self):
        g = dict(backend="netgen", size=1, type="surface", path="unused", port_sizing={})
        with self.assertRaisesRegex(ValueError, "locked surface"):
            surface.generate(g, 1, None)

    def test_omit_or_relabel_a_facet(self):
        points = np.vstack((np.zeros(3), np.eye(3)))
        cells = np.arange(4)[None, :]
        faces = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
        tags = np.array([1, 2, 3, 3])
        surface.validate_core(points, faces, tags, (points, cells, faces, tags))
        for front, labels in ((faces[:-1], tags[:-1]), (faces, tags[::-1])):
            with self.assertRaisesRegex(ValueError, "constrained core"):
                surface.validate_core(points, faces, tags, (points, cells, front, labels))


@unittest.skipUnless(find_spec("igl") and find_spec("tetgen"), "install eonmesh[surface]")
class StageTests(unittest.TestCase):
    @unittest.skipUnless(GMSH5, "install Gmsh 5")
    def test_reuse_one_front_without_rerunning_remeshing_or_layers(self):
        g = config()["geometry"]
        del g["surface_size"]
        with patch.object(surface, "_tetgen", side_effect=AssertionError("premature fill")):
            s = surface.prepare_surface(g, Path(g["path"]))
            front = surface_layers.prepare_layers(s.points, s.faces, s.tags, g, scale=0.001)
        reference = front.inner.copy()
        with (patch.object(surface, "prepare_surface", side_effect=AssertionError("remeshed")),
              patch.object(surface_layers, "prepare_layers", side_effect=AssertionError("relayered"))):
            for backend in (g, parallel(g)):
                with cad.meshing_report(backend) as log:
                    core = surface.fill_core(front.inner, front.faces, front.tags, backend)
                if log and not gmsh.isInitialized():
                    self.assertGreater(log["fills"][0]["parallel_exports"], 0)
                    self.assertFalse(log["fills"][0]["serial_fallback"])
                x, cells, faces, tags, layout = surface_layers.assemble(front, core)
                self.assertEqual(len(cells), len(core[1]) + 3 * len(layout["wedges"]))
                areas = surface._areas(x, faces, tags)
                for tag, value in surface._areas(s.points, s.faces, s.tags).items():
                    self.assertAlmostEqual(areas[tag], value)
                np.testing.assert_array_equal(front.inner, reference)

    @unittest.skipUnless(AUTO, "install eonmesh[centerline]")
    def test_integrated_automatic_branch(self):
        recipe = config()
        for g in ([recipe["geometry"], parallel(recipe["geometry"])] if GMSH5
                  else [recipe["geometry"]]):
            with self.subTest(backend=g["backend"]), tempfile.TemporaryDirectory() as tmp:
                src, out = Path(tmp) / "in.json", Path(tmp) / "out"
                src.write_text(json.dumps(dict(recipe, geometry=g)), encoding="utf-8")
                result = build(src, out)
                self.assertEqual(check(out), result)
                self.assertTrue(audit_bundle(out)["strict_pass"])
                manifest = load_json(out / "manifest.json")
                stats = manifest["surface_stages"]
                self.assertTrue(stats["locked"])
                self.assertEqual(stats["backend"], g["backend"])
                self.assertGreater(stats["core_tetrahedra"], 0)
                self.assertGreater(stats["refined_triangles"], stats["input_triangles"])
                self.assertEqual(stats["wall_triangles"], result["interface_faces"])
                self.assertEqual(stats["fluid_wedges"], 2 * result["interface_faces"])
                self.assertEqual(set(stats["ports"]), {"1", "101", "102"})
                for tag, port in stats["ports"].items():
                    patch_data = result["patches"][tag]
                    self.assertAlmostEqual(patch_data["area_m2"] * 1e6, port["area_before"])
                    self.assertEqual(patch_data["triangles"],
                                     port["after_triangles"] + port["rim_vertices"] * 4)
                if g["backend"] == "pdel3d":
                    self.assertEqual(manifest["gmsh_meshing"]["threads"], 2)
                    self.assertIn("gmsh", manifest["dependencies"])
                    self.assertNotIn("tetgen", manifest["dependencies"])
                prisms = load_json(out / "prisms.json")
                self.assertGreater(prisms["min_wedge_jacobian_m3"], 0)
                replay = prisms["prescribed_layer_thickness"]["branch_replay"]
                self.assertTrue(replay["final_stack_verified"])
