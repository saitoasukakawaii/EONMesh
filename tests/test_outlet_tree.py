"""CORE-07J: two junctions, three outlets, protected local splits."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eonmesh.bifurcation import assign_tree_ports, bifurcation_mesh, refine_junction
from eonmesh.quality import analyze

if __package__:
    from .branch_case import duct
else:
    from branch_case import duct


TREE = (101, (102, 103))


class TreeTests(unittest.TestCase):
    def test_port_order(self):
        openings = [dict(id=i+1, planar=True, center=x) for i,x in enumerate(
            [[6,5,1], [0,-5,1], [11,0,1], [-5,0,1]])]
        for order in (openings, openings[::-1]):
            ports = assign_tree_ports(order, [0,-5,1], [1,0,0])
            self.assertEqual([x["id"] for x in ports], [2,4,1,3])
            self.assertEqual([x["tag"] for x in ports], [1,101,102,103])
        with self.assertRaisesRegex(ValueError, "ambiguous outlet"):
            assign_tree_ports(openings, [0,-5,1], [0,1,0])

    def test_disjoint_stars_even_with_overlapping_radius(self):
        p,t,r,b = duct(tree=True)
        for tree in (TREE, [[103,102],101]):
            mesh, report = refine_junction(p,t,r,b,radius=.02,outlet_tree=tree,max_edges=4)
            self.assertEqual(len(report["junctions"]), 2)
            self.assertEqual(report["marked_cells"], len(t))
            self.assertNotIn("junction_m", report)
            parents = set()
            for i, expected_x in enumerate([0.,.006]):
                info = report["junctions"][i]
                self.assertLess(abs(info["junction_m"][0]-expected_x), .0015)
                self.assertEqual(info["split_count"], 4)
                splits = [s for s in report["splits"] if s["junction_index"] == i]
                self.assertEqual(len(splits), 4)
                for split in splits:
                    self.assertFalse(parents.intersection(split["cells"]))
                    parents.update(split["cells"])
            after = analyze(mesh["points"], mesh["tets"], mesh["regions"])
            self.assertEqual(len(t)+len(parents), len(mesh["tets"]))
            self.assertAlmostEqual(after.volumes.sum()*1e9, 96.)
            self.assertEqual({tuple(sorted(f)) for f in after.faces}, set(b))
            self.assertEqual(dict(mesh["boundary"]), b)

    def test_bad_tree_or_missing_port(self):
        args = duct(tree=True)
        for tree in ((101,102), (101,(102,102)), (101,(102,104)), (101,102,103),
                     ((101,102),103), (101,(102,True))):
            with self.subTest(tree=tree), self.assertRaises(ValueError):
                refine_junction(*args,radius=.003,outlet_tree=tree)

    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"), "requires surface backend")
    def test_open_four_port_surface(self):
        p,t,r,b = duct(tree=True)
        wall = [f for f in analyze(p,t,r).faces if b[tuple(sorted(f))] == 3]
        used, inverse = np.unique(wall, return_inverse=True)
        with TemporaryDirectory() as tmp:
            obj = Path(tmp)/"tree.obj"
            with obj.open("w") as stream:
                for x,y,z in p[used]*1000:
                    print("v",x,y,z,file=stream)
                for face in inverse.reshape(-1,3)+1:
                    print("f",*face,file=stream)
            mesh, report = bifurcation_mesh(
                obj, scale=.001, inlet_hint=[0,-5,1], outlet_axis=[1,0,0],
                max_volume=.08, junction_radius=3., max_edges=4, outlet_tree=TREE)
            self.assertEqual(len(report["junctions"]), 2)
            self.assertEqual({tag for _,tag in mesh["boundary"]}, {1,3,101,102,103})
            a = analyze(mesh["points"],mesh["tets"],mesh["regions"])
            self.assertAlmostEqual(a.volumes.sum()*1e9, 96., places=6)
