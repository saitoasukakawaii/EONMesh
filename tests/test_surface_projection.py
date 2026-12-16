"""Nearest triangle queries, wall error limits and graded prism layers."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eonmesh.curved_vessel import curved_vessel
from eonmesh.mixed_transition import audit_transition
from eonmesh.surface_projection import TriangleProjector
from eonmesh.vessel_transition import vessel_transition, optimize_vessel_transition
from eonmesh.wall_refinement import refine_wall

if __package__:
    from .wall_case import cylinder_rings, reference_cylinder
else:
    from wall_case import cylinder_rings, reference_cylinder


class SurfaceTests(unittest.TestCase):
    def test_interior_edge_vertex_and_tie(self):
        for order in ([0,1,2],[2,1,0]):
            p = TriangleProjector([[0,0,0],[1,0,0],[0,1,0]], [order])
            np.testing.assert_allclose(p([.2,.3,2]), [.2,.3,0])
            np.testing.assert_allclose(p([1,1,0]), [.5,.5,0])
            np.testing.assert_allclose(p([-1,-2,1]), [0,0,0])
        xyz = np.array([[0,0,0],[1,0,0],[0,1,0]])
        planes = np.vstack([xyz+[0,0,z] for z in [1,-1,*range(2,35)]])
        p = TriangleProjector(planes, np.arange(len(planes)).reshape(-1,3))
        np.testing.assert_allclose(p([.1,.2,0]), [.1,.2,1])

    def test_rotated_polygon_queries(self):
        xyz, faces = reference_cylinder()
        p = TriangleProjector(xyz, faces)
        for a in (np.arange(36)+.5)*np.pi/18:
            u = np.array([np.cos(a),np.sin(a),0.])
            expected = 2*np.cos(np.pi/36)*u
            np.testing.assert_allclose(p(1.8*u+[0,0,2]), expected+[0,0,2], atol=1e-13)
            np.testing.assert_allclose(p(2.1*u+[0,0,6]), expected+[0,0,4], atol=1e-13)

    @unittest.skipUnless(find_spec("meshio"), "meshio required for STL files")
    def test_stl_units_and_encoding(self):
        import meshio
        xyz, faces = reference_cylinder()
        with TemporaryDirectory() as directory:
            path = Path(directory)/"wall.stl"
            for binary in (False,True):
                meshio.write_points_cells(path, xyz, [("triangle",faces)], binary=binary)
                p = TriangleProjector.from_stl(path, units="mm")
                np.testing.assert_allclose(p([.0021,0,.001]), [.002,0,.001], atol=1e-10)
            with self.assertRaises(ValueError):
                TriangleProjector.from_stl(path, units="unknown")

    def test_sampled_error_includes_face_interiors(self):
        xyz, faces = reference_cylinder()
        p = TriangleProjector(.001*xyz, faces)
        m,_ = curved_vessel(cylinder_rings(), wall_fraction=.3)
        args = [m[k] for k in ("points","tets","regions","boundary")]
        opts = dict(target_size=.0013, max_edges=8, min_height=.0004, project=p,
                    max_displacement=.00012)
        _, report = refine_wall(*args, max_surface_error=.00007, **opts)
        audit = report["surface_error"]
        self.assertLess(audit["maxima_m"]["vertices"], 1e-15)
        self.assertGreater(audit["maxima_m"]["centroids"], .00005)
        self.assertAlmostEqual(audit["max_m"]*1000, 2*(np.cos(np.pi/36)-np.cos(np.pi/12)))
        self.assertEqual(report["after"]["interface_nodes"], 68)
        with self.assertRaisesRegex(ValueError, "sampled wall error"):
            refine_wall(*args, max_surface_error=.00005, **opts)

    def test_multilayer_geometry(self):
        rings = cylinder_rings()
        mesh, report = optimize_vessel_transition(
            rings, core_fractions=[.55,.65,.7], wall_fraction=.3,
            fluid_layers=3, solid_layers=2, fluid_growth=1.4, solid_growth=1.2)
        xyz = mesh["points"].reshape(5,73,3)
        np.testing.assert_array_equal(xyz[:,37:49], rings)
        widths = np.diff(xyz[0,1::12,0])/.002
        np.testing.assert_allclose(widths[:3][::-1], report["fluid_spacing"])
        np.testing.assert_allclose(widths[3:], report["solid_spacing"])
        np.testing.assert_allclose(widths[:2]/widths[1:3], 1.4)
        self.assertAlmostEqual(widths[4]/widths[3], 1.2)
        self.assertAlmostEqual(widths[:3].sum(), 1-report["core_fraction"])
        self.assertAlmostEqual(widths[3:].sum(), .3)
        audit = audit_transition(**{k:mesh[k] for k in ("points","tets","pyramids","wedges")})
        for tag,volume in [(10,48.),(20,33.12)]:
            self.assertAlmostEqual(audit["volumes"][mesh["regions"]==tag].sum()*1e9,volume)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            TriangleProjector([[0,0,0],[1,0,0],[2,0,0]], [[0,1,2]])
        for options in (dict(solid_layers=2), dict(fluid_layers=True), dict(fluid_growth=0),
                        dict(fluid_layers=1000), dict(fluid_layers=50,fluid_growth=.1)):
            with self.assertRaises(ValueError):
                vessel_transition(cylinder_rings(), **options)
