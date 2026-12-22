import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from eonmesh.domains import split
from eonmesh.quality import analyze
from eonmesh.topology import audit_domains

POINTS = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1], [0., 0, -1]])
TETS = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])


def domain(points, cells):
    regions = np.full(len(cells), 10)
    a = analyze(points, cells, regions)
    return split(points, cells, regions, a, np.full(len(a.faces), 3))[0]


class TopologyTests(unittest.TestCase):
    def test_separate_lumens_require_a_solid_and_two_open_caps_each(self):
        fluid=domain(np.vstack((POINTS,POINTS+4)),np.vstack((TETS,TETS+5)))
        solid=domain(POINTS,TETS)
        solid.region=20
        solid.name="solid"
        spec={"type":"tet_mesh","fluid_components":2}
        with self.assertRaises(ValueError):
            audit_domains([fluid],geometry=spec)
        for part in (fluid.faces[:,0]<5,fluid.faces[:,0]>=5):
            fluid.tags[np.flatnonzero(part)[:2]]=[1,2]
        self.assertFalse(audit_domains([fluid,solid])["strict_pass"])
        self.assertTrue(audit_domains([fluid,solid],geometry=spec)["strict_pass"])
        fluid.tags[fluid.tags==2]=3
        self.assertFalse(audit_domains([fluid,solid],geometry=spec)["strict_pass"])
        with self.assertRaises(ValueError):
            audit_domains([fluid,solid],geometry=dict(spec,fluid_components=3))

    def test_face_connected(self):
        r = audit_domains([domain(POINTS, TETS)])
        self.assertTrue(r["strict_pass"])
        f = r["domains"]["fluid"]
        self.assertEqual(f["component_sizes"], [2])
        self.assertEqual(f["boundary"]["component_sizes"], [6])
        self.assertEqual(f["boundary"]["open_edges"], 0)
        self.assertEqual(f["boundary"]["orientation_conflicts"], 0)

    def test_disconnected_tetrahedra(self):
        points = np.vstack((POINTS[:4], POINTS[:4] + 3))
        cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
        r = audit_domains([domain(points, cells)])
        self.assertFalse(r["strict_pass"])
        self.assertEqual(r["domains"]["fluid"]["component_sizes"], [1, 1])
        self.assertEqual(r["domains"]["fluid"]["boundary"]["component_sizes"], [4, 4])

    def test_edge_only_contact_is_nonmanifold(self):
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1],
                           [0., -1, 0], [0., 0, -1]])
        cells = np.array([[0, 1, 2, 3], [0, 1, 4, 5]])
        r = audit_domains([domain(points, cells)])
        self.assertFalse(r["strict_pass"])
        f = r["domains"]["fluid"]
        self.assertEqual(f["component_sizes"], [1, 1])
        self.assertEqual(f["boundary"]["nonmanifold_edges"], 1)

    def test_open_patch_and_orientation(self):
        d = domain(POINTS, TETS)
        d.tags[0] = 1
        r = audit_domains([d])
        self.assertTrue(r["strict_pass"])
        self.assertEqual(r["domains"]["fluid"]["patches"]["1"]["open_edges"], 3)
        d.faces[0] = d.faces[0, ::-1]
        r = audit_domains([d])
        self.assertFalse(r["strict_pass"])
        self.assertEqual(r["domains"]["fluid"]["boundary"]["orientation_conflicts"], 3)

    def test_exported_fsi_cli(self):
        from eonmesh.bundle import build
        from eonmesh.cli import main
        from eonmesh.config import load_json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_json(Path(__file__).resolve().parents[1] / "examples" / "tube-fsi.json")
            cfg["geometry"].update(sectors=8, radial_layers=2, axial_size=5)
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(cfg), encoding="utf-8")
            out = root / "mesh"
            build(recipe, out)
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["topology", str(out), "--strict"]), 0)
            r = json.loads(stdout.getvalue())
            self.assertTrue(r["strict_pass"])
            self.assertEqual(set(r["domains"]), {"fluid", "solid"})
            self.assertEqual(r["domains"]["fluid"]["patches"]["3"]["components"], 1)
            self.assertEqual(r["domains"]["solid"]["patches"]["13"]["components"], 1)
