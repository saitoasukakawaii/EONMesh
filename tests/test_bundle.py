"""Exercise files as consumed by an external reader, including intentional corruptions."""

import csv
import hashlib
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh.bundle import build, check
from eonmesh.cli import main
from eonmesh.config import load_json, recipe
from eonmesh.domains import interface_pairs, label_faces, split
from eonmesh.quality import analyze
from eonmesh.tube import generate

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def parse_msh(path):
    rows = path.read_text(encoding="ascii").splitlines()
    assert rows[:4] == ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes"]
    count = int(rows[4])
    nodes = {}
    for i, row in enumerate(rows[5 : 5 + count], 1):
        key, x, y, z = row.split()
        assert int(key) == i
        nodes[i] = np.array([float(x), float(y), float(z)])
    assert rows[5 + count : 7 + count] == ["$EndNodes", "$Elements"]
    assert int(rows[7 + count]) == len(rows[8 + count : -1]) and rows[-1] == "$EndElements"
    groups = {}
    for i, row in enumerate(rows[8 + count : -1], 1):
        eid, kind, n, physical, geometric, *indices = map(int, row.split())
        assert i == eid and n == 2 and physical == geometric
        assert len(indices) == {2: 3, 4: 4}[kind]
        assert all(k in nodes for k in indices)
        groups.setdefault(physical, []).append(indices)
    return nodes, groups


class BundleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "mesh"
        self.input = self.root / "test.json"
        self.cfg = load_json(EXAMPLES / "tube-fsi.json")
        self.cfg["geometry"].update(sectors=8, radial_layers=2, axial_size=5)
        self.input.write_text(json.dumps(self.cfg))

    def test_round_trip_and_interface_normals(self):
        report = build(self.input, self.out)
        self.assertEqual(report, check(self.out))
        f, ff = parse_msh(self.out / "fluid.msh")
        s, sf = parse_msh(self.out / "solid.msh")
        self.assertEqual(set(ff), {1, 2, 3, 10})
        self.assertEqual(set(sf), {11, 12, 13, 14, 20})
        with (self.out / "interface.csv").open() as stream:
            pairs = list(csv.DictReader(stream))
        mapping = {int(row["solid_node_id"]): int(row["fluid_node_id"]) for row in pairs}
        self.assertEqual(len(mapping), report["interface_nodes"])
        self.assertEqual(set(mapping), set(np.ravel(sf[13])))
        self.assertEqual(set(mapping.values()), set(np.ravel(ff[3])))
        for j, i in mapping.items():
            np.testing.assert_array_equal(f[i], s[j])

        def normal(nodes, tri):
            a, b, c = (nodes[i] for i in tri)
            return np.cross(b - a, c - a)

        normals = {tuple(sorted(face)): normal(f, face) for face in ff[3]}
        for face in sf[13]:
            key = tuple(sorted(mapping[i] for i in face))
            np.testing.assert_allclose(normals.pop(key), -normal(s, face), atol=1e-19)
        self.assertFalse(normals)
        self.assertEqual(len(ff[10]) + len(sf[20]), report["tetrahedra"])
        self.assertAlmostEqual(max(p[0] for p in f.values()), 0.04)
        self.assertEqual(
            load_json(self.out / "eonsim.json")["fsi"]["domains"]["solid_interface"], 13
        )

    def test_cfd_and_cli(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(
                main(["build", str(EXAMPLES / "tube-cfd.json"), "-o", str(self.out)]), 0
            )
            self.assertEqual(main(["check", str(self.out)]), 0)
        self.assertIn("12600 Tet4", output.getvalue())
        self.assertFalse((self.out / "solid.msh").exists())
        self.assertFalse((self.out / "interface.csv").exists())
        self.assertEqual(load_json(self.out / "eonsim.json"), {"mesh": "fluid.msh"})
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["build", str(self.input), "-o", str(self.out)]), 1)
        self.assertEqual(check(self.out)["mode"], "cfd")

    def test_quality_abort_and_failed_write_leave_no_output(self):
        cfg = dict(self.cfg, quality={"min_mean_ratio": 1})
        self.input.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "mean ratio"):
            build(self.input, self.out)
        self.input.write_text(json.dumps(self.cfg))
        with patch("eonmesh.bundle._write_vtu", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                build(self.input, self.out)
        self.assertEqual(list(self.root.iterdir()), [self.input])

    def test_manifest_and_semantic_corruption(self):
        build(self.input, self.out)
        path = self.out / "fluid.msh"
        body = path.read_text()
        self.assertIn(" 2 2 1 1 ", body)
        path.write_text(body.replace(" 2 2 1 1 ", " 2 2 2 2 ", 1))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            check(self.out)
        manifest = load_json(self.out / "manifest.json")
        manifest["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.out / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "labels"):
            check(self.out)

    def test_reject_invalid_config(self):
        for update in (
            {"version": True},
            {"units": "ft"},
            {"unknown": 1},
            {"quality": {"min_mean_ratio": 2}},
            {"geometry": {"type": "other"}},
        ):
            self.input.write_text(json.dumps({**self.cfg, **update}))
            with self.assertRaises(ValueError):
                recipe(self.input)
        for raw in ('{"x":1,"x":2}', '{"x":NaN}'):
            self.input.write_text(raw)
            with self.assertRaises(ValueError):
                load_json(self.input)

    def test_interface_mismatch(self):
        p, c, r, b = generate(self.cfg["geometry"], 0.001)
        a = analyze(p, c, r)
        f, s = split(p, c, r, a, label_faces(a, b))
        index = np.flatnonzero(s.tags == 13)[0]
        s.faces[index] = s.faces[index, ::-1]
        with self.assertRaisesRegex(ValueError, "normals"):
            interface_pairs(f, s)
        s.points[s.faces[index, 0], 0] += 1e-8
        with self.assertRaisesRegex(ValueError, "unmatched"):
            interface_pairs(f, s)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            interface_pairs(f, s, tolerance=1)

    @unittest.skipUnless(find_spec("tetgen"), "install eonmesh[surface]")
    def test_surface_fsi_and_cfd(self):
        report = build(EXAMPLES / "surface-fsi.json", self.out)
        self.assertGreater(report["interface_faces"], 0)
        self.assertEqual(report["regions"]["20"]["tetrahedra"], 6 * report["interface_faces"])
        self.assertAlmostEqual(
            report["regions"]["10"]["volume"]["sum"], 5 * 4 * math.sqrt(2) * 2 * 1e-9, delta=1e-15
        )
        cfg = load_json(EXAMPLES / "surface-fsi.json")
        g = cfg["geometry"]
        del g["wall"]
        (self.root / "lumen.obj").write_bytes((EXAMPLES / "lumen.obj").read_bytes())
        g["ports"][1]["tag"] = 101
        self.input.write_text(json.dumps(cfg))
        cfd = build(self.input, self.root / "single")
        self.assertEqual(set(cfd["patches"]), {"1", "3", "101"})
        self.assertAlmostEqual(
            cfd["volume"]["sum"], report["regions"]["10"]["volume"]["sum"], delta=1e-15
        )
        g["ports"].pop()
        self.input.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "opening"):
            build(self.input, self.root / "incomplete")
        self.assertFalse((self.root / "incomplete").exists())

    @unittest.skipUnless(find_spec("gmsh"), "install eonmesh[cad]")
    def test_cad_recipe(self):
        report = build(EXAMPLES / "cad-fsi.json", self.out)
        self.assertGreater(report["interface_nodes"], 0)
        self.assertAlmostEqual(report["volume"]["sum"], math.pi * 2.2**2 * 8 * 1e-9, delta=3e-9)
        self.assertEqual(check(self.out), report)
