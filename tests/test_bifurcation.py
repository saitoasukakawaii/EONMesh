from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from eonmesh.bifurcation import assign_ports, bifurcation_mesh, refine_junction
from eonmesh.quality import analyze
from eonmesh.transition_msh import write_transition_msh

if __package__:
    from .branch_case import duct
else:
    from branch_case import duct


class BranchTests(unittest.TestCase):
    def test_port_identity_and_ambiguity(self):
        ports = [dict(id=i+1, center=c, planar=True) for i,c in
                 enumerate([[-2,0,3],[0,0,-3],[2,0,3]])]
        for order in (ports, ports[::-1]):
            tags = assign_ports(order, [0,0,-3], [1,0,0])
            self.assertEqual({a["id"]:a["tag"] for a in tags}, {2:1,1:101,3:102})
        with self.assertRaisesRegex(ValueError, "ambiguous inlet"):
            assign_ports(ports, [0,0,3], [1,0,0])
        with self.assertRaisesRegex(ValueError, "outlet ordering"):
            assign_ports(ports, [0,0,-3], [0,1,0])

    def test_local_refinement(self):
        p, t, r, b = duct()
        mesh, report = refine_junction(p,t,r,b,radius=.002,max_edges=10)
        self.assertGreater(len(report["splits"]), 0)
        self.assertLess(report["marked_cells"], len(t)//2)
        center = np.asarray(report["junction_m"])
        self.assertLess(np.linalg.norm(center-[0,0,.001]), .0015)
        for split in report["splits"]:
            centroids = p[t[split["cells"]]].mean(axis=1)
            self.assertTrue(np.all(np.linalg.norm(centroids-center,axis=1) <= .002))
        out = analyze(mesh["points"], mesh["tets"], mesh["regions"])
        self.assertEqual(set(b), {tuple(sorted(f)) for f in out.faces})
        self.assertAlmostEqual(out.volumes.sum()*1e9, 56.)
        self.assertEqual(dict(mesh["boundary"]), b)
        np.testing.assert_array_equal(mesh["points"][:len(p)], p)

    def test_reject_missing_cap_or_tiny_radius(self):
        p,t,r,b = duct()
        with self.assertRaisesRegex(ValueError, "no eligible"):
            refine_junction(p,t,r,b,radius=1e-10)
        wrong = {k:3 if v == 102 else v for k,v in b.items()}
        with self.assertRaisesRegex(ValueError, "missing"):
            refine_junction(p,t,r,wrong,radius=.002)

    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"), "requires surface backend")
    def test_y_lumen_with_real_wall_and_both_outlets(self):
        source = Path(__file__).resolve().parents[1]/"examples"/"branch.obj"
        mesh, report = bifurcation_mesh(
            source, scale=.001, inlet_hint=[0,0,-3], outlet_axis=[1,0,0],
            max_volume=.05, junction_radius=1.5, max_edges=16,
            wall=dict(thickness=.18, layers=2, smoothing_iterations=5))
        self.assertGreater(report["final_cells"], report["initial_cells"])
        self.assertEqual([p["id"] for p in report["ports"]], [2,1,3])
        self.assertEqual({v for _,v in mesh["boundary"]}, {1,101,102,11,12,14})
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"y"
            write_transition_msh(out, **mesh)
            mapping = json.loads((out/"interface.json").read_text())
            self.assertGreater(len(mapping["mixed_triangles"]), 0)
            text = (out/"fluid.msh").read_text()
            lines = text.splitlines()
            x = {i:float(lines[4+i].split()[1]) for i in range(1, int(lines[4])+1)}
            seen = set()
            for line in text.split("$Elements\n")[1].splitlines()[1:-1]:
                values = list(map(int,line.split()))
                if values[1] == 2 and values[3] in (101,102):
                    seen.add(values[3])
                    self.assertTrue(all((values[3]-101.5)*x[i] > 0 for i in values[5:]))
            self.assertEqual(seen, {101,102})
