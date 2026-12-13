import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh import cad
from eonmesh.domains import interface_pairs, label_faces, split
from eonmesh.quality import analyze

try:
    import gmsh
except ImportError:
    gmsh = None


@unittest.skipIf(gmsh is None, "install eonmesh[cad]")
class CADTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)

    def write(self, name, *, pair=False):
        path = self.base / name
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("fixture")
            occ = gmsh.model.occ
            if pair:
                # Intentionally nested, unfragmented solids. A single conforming
                # lateral surface must be created by the importer.
                for radius in (1.0, 1.5):
                    occ.addCylinder(0, 0, 0, 3, 0, 0, radius)
            else:
                occ.addBox(0, 0, 0, 3, 2, 2)
            occ.synchronize()
            gmsh.write(str(path))
        finally:
            gmsh.finalize()
        return path

    def box(self):
        path = self.write("box.brep")
        info = cad.inspect(path, "cm")
        self.assertEqual(len(info["volumes"]), 1)
        self.assertEqual(len(info["surfaces"]), 6)
        self.assertAlmostEqual(info["volumes"][0]["volume"], 12)
        ends = sorted(info["surfaces"], key=lambda s: s["center_of_mass"][0])
        return path, {
            "type": "cad",
            "path": path.name,
            "size": 0.6,
            "volumes": {"10": [info["volumes"][0]["id"]]},
            "surfaces": {"1": [ends[0]["id"]], "2": [ends[-1]["id"]]},
        }

    def check_mesh(self, data, tags):
        points, tets, regions, boundary = data
        result = analyze(points, tets, regions)
        exterior = result.faces[result.neighbors < 0]
        self.assertSetEqual(set(boundary), {tuple(sorted(f)) for f in exterior})
        self.assertEqual(set(boundary.values()), tags)
        for tri, tag in boundary.items():
            if tag in (1, 2, 11, 12):
                x = points[list(tri), 0]
                np.testing.assert_allclose(
                    x, 0 if tag in (1, 11) else points[:, 0].max(), atol=1e-13
                )
        return result

    def test_brep_single_and_refinement(self):
        path, cfg = self.box()
        data = cad.generate(cfg, 0.01, path)
        result = self.check_mesh(data, {1, 2, 3})
        np.testing.assert_allclose(data[0].max(axis=0), [0.03, 0.02, 0.02])
        self.assertAlmostEqual(result.volumes.sum(), 12e-6, places=15)
        self.assertEqual(result.report["interface_faces"], 0)
        cfg["refinement_balls"] = [
            {"center": [0, 1, 1], "radius": 1.3, "size": 0.2},
            {"center": [3, 1, 1], "radius": 1.0, "size": 0.3},
        ]
        refined = self.check_mesh(cad.generate(cfg, 0.01, path), {1, 2, 3})
        self.assertGreater(len(refined.volumes), len(result.volumes))
        self.assertFalse(gmsh.isInitialized())

    def test_closed_and_multiple_outlets(self):
        path, cfg = self.box()
        closed = cad.generate({**cfg, "surfaces": {}}, 0.01, path)
        self.check_mesh(closed, {3})
        caps = cfg["surfaces"]
        sides = [
            f["id"]
            for f in cad.inspect(path, "cm")["surfaces"]
            if f["id"] not in caps["1"] + caps["2"]
        ]
        caps["100"] = [sides[0]]
        self.check_mesh(cad.generate(cfg, 0.01, path), {1, 2, 3, 100})

    def test_step_tube_post_fragment_tags(self):
        path = self.write("tube.step", pair=True)
        with self.assertRaisesRegex(ValueError, "mm"):
            cad.inspect(path, "m")
        info = json.loads(json.dumps(cad.inspect(path, "mm"), allow_nan=False))
        fluid, wall = sorted(info["volumes"], key=lambda v: v["volume"])
        self.assertAlmostEqual(fluid["volume"], 3 * np.pi)
        self.assertAlmostEqual(wall["volume"], 3 * np.pi * (1.5**2 - 1))
        tags = {}
        shared = []
        for face in info["surfaces"]:
            parents = face["adjacent_volumes"]
            if len(parents) == 2:
                self.assertEqual(set(parents), {fluid["id"], wall["id"]})
                shared.append(face["id"])
            x = face["center_of_mass"][0]
            if abs(x) < 1e-9 or abs(x - 3) < 1e-9:
                tag = (1 if x < 1 else 2) + (10 if wall["id"] in parents else 0)
                tags[str(tag)] = [face["id"]]
        self.assertEqual(len(shared), 1)
        cfg = {
            "type": "cad",
            "path": path.name,
            "size": 0.4,
            "volumes": {"10": [fluid["id"]], "20": [wall["id"]]},
            "surfaces": tags,
        }
        data = cad.generate(cfg, 0.001, path)
        result = self.check_mesh(data, {1, 2, 11, 12, 14})
        self.assertGreater(result.report["interface_faces"], 0)
        domains = split(*data[:3], result, label_faces(result, data[3]))
        self.assertEqual(
            len(interface_pairs(*domains)), len(np.unique(result.faces[result.neighbors >= 0]))
        )
        interface = data[0][result.faces[result.neighbors >= 0]]
        np.testing.assert_allclose(np.linalg.norm(interface[:, :, 1:], axis=2), 0.001)
        for region, volume in [(10, fluid), (20, wall)]:
            value = result.volumes[data[2] == region].sum()
            self.assertAlmostEqual(value / (volume["volume"] * 1e-9), 1, delta=0.08)
        cfg["surfaces"]["14"] = shared
        with self.assertRaisesRegex(ValueError, "internal surface"):
            cad.generate(cfg, 0.001, path)
        self.assertFalse(gmsh.isInitialized())

    def test_strict_mapping_and_options(self):
        path, cfg = self.box()
        inlet = cfg["surfaces"]["1"]
        for change in [
            {"unexpected": 1},
            {"size": True},
            {"size": 0},
            {"volumes": {"99": [1]}},
            {"volumes": {"10": [1, 2]}},
            {"volumes": {"10": [1], "20": [1]}},
            {"volumes": {"10": [True]}},
            {"surfaces": {"1": inlet}},
            {"surfaces": {"1": inlet, "2": inlet}},
            {"surfaces": {"1": inlet, "2": [999]}},
            {"surfaces": {**cfg["surfaces"], "13": [4]}},
            {"refinement_balls": [{"center": [1, 1, 1], "radius": 1, "size": 1}]},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                cad.generate({**cfg, **change}, 0.01, path)
            self.assertFalse(gmsh.isInitialized())

    def test_preserve_external_session_on_success_and_error(self):
        path, cfg = self.box()
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        self.addCleanup(gmsh.finalize)
        gmsh.model.add("original")
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        models = gmsh.model.list()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 42)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        cad.generate(cfg, 0.01, path)
        with self.assertRaises(ValueError):
            cad.generate({**cfg, "surfaces": {"1": [1]}}, 0.01, path)
        self.assertEqual(gmsh.model.list(), models)
        self.assertEqual(gmsh.model.getCurrent(), "original")
        self.assertEqual(len(gmsh.model.getEntities(3)), 1)
        self.assertEqual(gmsh.option.getNumber("Mesh.MeshSizeMax"), 42)
        self.assertEqual(gmsh.option.getString("Geometry.OCCTargetUnit"), "M")
