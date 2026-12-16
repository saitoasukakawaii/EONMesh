"""Independent reference checks and actual CAD/layer bundle round trips."""
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import surface_prep
from eonmesh.bundle import build, check
from eonmesh.surface import _directions
from eonmesh.surface_layers import port_geometry

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
if find_spec("_eonmesh"):
    import _eonmesh as cpp
else:
    cpp = None


@unittest.skipUnless(cpp is not None and hasattr(cpp, "cad_mesh"), "requires native 0.4")
class ConstructionTests(unittest.TestCase):
    def test_sparse_cad(self):
        ids = np.array([2**36, 8, 15, 3])
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]])
        faces = ids[[[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]]

        def load(nodes=ids, boundary=faces):
            return cpp.cad_mesh(nodes, points, ids[None, :], np.array([10]),
                                boundary, np.arange(len(boundary)) + 1, .001)

        p, t, r, tags = load()
        np.testing.assert_array_equal(p[t[0]], points * .001)
        self.assertEqual((r.tolist(), len(tags)), ([10], 4))
        for bad in (dict(nodes=ids+1), dict(nodes=np.ones_like(ids)), dict(boundary=faces[:-1]),
                    dict(boundary=np.vstack([faces, faces[0]]))):
            with self.assertRaises(ValueError):
                load(**bad)

    def test_openings_and_fans(self):
        ports = [{"id": 1, "tag": 1}, {"id": 2, "tag": 2}]
        path = EXAMPLES / "lumen.obj"
        ref = surface_prep.prepare(path, ports)
        actual = surface_prep.prepare(path, ports, kernel="native")
        for a, b in zip(ref, actual):
            np.testing.assert_array_equal(a, b)
        p, f, tags = actual
        wall = f[tags == 3]
        nodes = np.unique(wall)
        planes, _ = port_geometry(p, f, tags, nodes)
        rim = np.concatenate([ids for ids, _ in planes])
        normals = np.vstack([np.tile(v, (len(ids), 1)) for ids, v in planes])
        direction = cpp.wall_normals(p, wall, nodes, rim, normals, 3)
        np.testing.assert_allclose(direction, _directions(p, wall, nodes, planes, 3), atol=1e-13)
        with self.assertRaises(ValueError):
            cpp.wall_normals(p, wall, nodes, rim, normals*2, 0)
        for bad in ([[0, 1, 2], [2, 1, 0]], [[0, 1, 2], [3, 4, 5]],
                    [[0, 1, 2], [1, 0, 3], [0, 1, 4]]):
            with self.assertRaises(ValueError):
                cpp.orient_surface(np.array(bad), np.max(bad)+1)
        uv = np.array([[0., 0], [1, 0], [1, 1], [.5, .25], [0, 1]])
        ids = np.arange(5)
        np.testing.assert_equal(cpp.cap(ids, uv), surface_prep._cap(ids, uv))
        with self.assertRaises(ValueError):
            cpp.cap(np.arange(4), uv[[0, 2, 1, 4]])
        with self.assertRaises(ValueError):
            cpp.split_layer(wall, np.arange(len(p)), np.arange(len(p)))

    def case(self, example, layers=False):
        cfg = json.loads((EXAMPLES / example).read_text())
        g = cfg["geometry"]
        g["path"] = str(EXAMPLES / g["path"])
        g["kernel"] = "native"
        if layers:
            g["boundary_layer"] = dict(thickness=.15, layers=2, growth=1.2, smoothing_iterations=2)
        with tempfile.TemporaryDirectory() as tmp:
            recipe, out = Path(tmp)/"input.json", Path(tmp)/"mesh"
            recipe.write_text(json.dumps(cfg))
            result = build(recipe, out)
            self.assertEqual(result, check(out))
            self.assertGreater(result["interface_faces"], 0)
            if layers:
                report = json.loads((out/"prisms.json").read_text())
                self.assertEqual(report["fluid_wedges"], 2 * result["interface_faces"])
                self.assertGreater(report["min_wedge_jacobian_m3"], 0)
                self.assertAlmostEqual(result["regions"]["10"]["volume"]["sum"] * 1e9,
                                       40*np.sqrt(2), places=5)

    @unittest.skipUnless(find_spec("gmsh"), "requires Gmsh")
    def test_real_cad(self):
        self.case("cad-fsi.json")

    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"), "requires TetGen and CGAL")
    def test_real_layers(self):
        self.case("surface-fsi.json", True)
