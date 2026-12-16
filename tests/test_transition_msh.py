"""Gmsh record checks independent of the production writer."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eonmesh.transition_msh import write_transition_msh


def read(path):
    lines = path.read_text(encoding="ascii").splitlines()
    n = int(lines[4])
    points = np.array([list(map(float, row.split()[1:])) for row in lines[5:5+n]])
    rows = [list(map(int, row.split())) for row in lines[8+n:-1]]
    assert int(lines[7+n]) == len(rows)
    assert all(row[2] == 2 and row[3] == row[4] for row in rows)
    return points, [(row[1], row[3], tuple(i-1 for i in row[5:])) for row in rows]


class TransitionMshTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "out"
        self.p = np.array([[0.,0.,0.],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1],
                           [.5,-1,.5],[.5,-.5,-.5]]) * .001
        self.cells = dict(tets=[[0,1,6,7]], wedges=[[0,1,2,3,4,5]],
                          pyramids=[[0,1,4,3,6]])
        self.faces = [(0,1,2),(3,4,5),(1,2,5,4),(0,2,5,3),(1,4,6),
                      (3,4,6),(0,3,6),(1,6,7),(0,6,7),(0,1,7)]

    def write(self, regions=(10,20,10)):
        return write_transition_msh(self.path, self.p, regions=regions,
                                    boundary=[(f, 100+i) for i,f in enumerate(self.faces)],
                                    **self.cells)

    def test_split_domains_and_opposite_quadrilateral_traces(self):
        self.assertEqual(self.write(), {"fluid.msh":3, "solid.msh":3})
        p, mixed = read(self.path / "mixed.msh")
        np.testing.assert_array_equal(p, self.p)
        self.assertEqual([(k,t) for k,t,_ in mixed[-3:]], [(4,10),(6,20),(7,10)])
        self.assertEqual([k for k,t,_ in mixed if t == 3], [3])
        traces = []
        for name, tag, expected in (("fluid",3,1/8+1/3), ("solid",13,1/2)):
            p, rows = read(self.path / (name+".msh"))
            self.assertEqual({k for k,_,_ in rows}, {2,4})
            tet = np.array([row for k,_,row in rows if k == 4])
            v = np.linalg.det(p[tet[:,1:]] - p[tet[:,:1]]) / 6
            self.assertTrue((v > 0).all())
            self.assertAlmostEqual(v.sum()*1e9, expected)
            faces = [p[list(f)] for k,t,f in rows if k == 2 and t == tag]
            self.assertEqual(len(faces), 2)
            traces.append({tuple(sorted(map(tuple, f))): np.cross(f[1]-f[0],f[2]-f[0])
                           for f in faces})
        self.assertEqual(traces[0].keys(), traces[1].keys())
        for key in traces[0]:
            np.testing.assert_array_equal(traces[0][key], -traces[1][key])

    def test_triangular_interface_and_global_renumbering(self):
        order = np.array([7,4,3,5,1,6,0,2])
        ids = np.argsort(order)
        self.p = self.p[order]
        self.cells = {key: ids[value] for key,value in self.cells.items()}
        self.faces = [ids[list(f)] for f in self.faces]
        self.assertEqual(self.write([20,10,10]), {"fluid.msh":5, "solid.msh":1})
        for name, tag in (("fluid",3), ("solid",13)):
            p, rows = read(self.path / (name+".msh"))
            interface = [f for k,t,f in rows if k == 2 and t == tag]
            self.assertEqual(len(interface), 1)
            self.assertEqual(set(map(tuple, p[list(interface[0])])),
                             set(map(tuple, self.p[ids[[0,1,6]]])))

    def test_interface_map_matches_both_files(self):
        self.write()
        mapping = json.loads((self.path / "interface.json").read_text())
        self.assertEqual(mapping["columns"], ["mixed", "fluid", "solid"])
        self.assertEqual(mapping["fluid_tag"], 3)
        self.assertEqual(mapping["solid_tag"], 13)
        ids = np.asarray(mapping["nodes"]) - 1
        np.testing.assert_array_equal(ids[:,0], [0,1,3,4])
        def rotate(f):
            start = f.index(min(f))
            return f[start:] + f[:start]
        mixed = [tuple(i-1 for i in tri) for tri in mapping["mixed_triangles"]]
        self.assertEqual(len(mixed), 2)
        for col, name, tag in ((1,"fluid",3), (2,"solid",13)):
            p, rows = read(self.path / (name+".msh"))
            np.testing.assert_array_equal(p[ids[:,col]], self.p[ids[:,0]])
            local = dict(zip(ids[:,0], ids[:,col]))
            expected = [tuple(local[i] for i in tri) for tri in mixed]
            if name == "solid":
                expected = [tri[::-1] for tri in expected]
            actual = [f for k,t,f in rows if k == 2 and t == tag]
            self.assertCountEqual(list(map(rotate, actual)), list(map(rotate, expected)))

    def test_disjoint_domain_tags_required(self):
        for tags in ([5]*10, [3]*4+[4]*6, [14]*4+[13]*6):
            with self.subTest(tags=tags), self.assertRaisesRegex(ValueError, "disjoint"):
                write_transition_msh(self.path, self.p, regions=[10,20,10],
                                     boundary=list(zip(self.faces, tags)), **self.cells)
            self.assertFalse(self.path.exists())

    def test_single_domain_and_overwrite_guard(self):
        self.assertEqual(self.write([10]*3), {"fluid.msh":6})
        self.assertFalse((self.path / "interface.json").exists())
        _, rows = read(self.path / "fluid.msh")
        self.assertEqual(sorted(t for k,t,_ in rows if k == 2),
                         sorted(list(range(100,110))+[102,103]))
        with self.assertRaises(FileExistsError):
            self.write()

    def test_bad_labels(self):
        for faces in (self.faces[:-1], self.faces+self.faces[:1],
                      self.faces+[(0,1,6)], self.faces[:2]+[(1,5,2,4)]+self.faces[3:]):
            with self.assertRaises(ValueError):
                write_transition_msh(self.path, self.p, regions=[10]*3,
                                     boundary=[(f, 1) for f in faces], **self.cells)
            self.assertFalse(self.path.exists())

    def test_warp_and_reserved_ids(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            write_transition_msh(self.path, self.p, regions=[10,20,10],
                                 boundary=[(f,3) for f in self.faces], **self.cells)
        self.p[5,0] += .00001
        with self.assertRaisesRegex(ValueError, "planar"):
            self.write()
        self.assertFalse(self.path.exists())

    @unittest.skipUnless(find_spec("meshio"), "requires meshio")
    def test_meshio_roundtrip(self):
        import meshio

        self.write()
        for name in ("mixed", "fluid", "solid"):
            path = self.path / (name+".msh")
            p, rows = read(path)
            mesh = meshio.read(path)
            np.testing.assert_array_equal(mesh.points, p)
            np.testing.assert_array_equal(np.concatenate(mesh.cell_data["gmsh:physical"]),
                                          [tag for _,tag,_ in rows])
            self.assertEqual([tuple(row) for block in mesh.cells for row in block.data],
                             [row for _,_,row in rows])
