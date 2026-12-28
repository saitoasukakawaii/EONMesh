"""End-to-end checks with sparse Gmsh IDs, unequal face areas and two MPI ranks."""

import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from eonmesh.cli import main

if find_spec("scipy"):
    from eonmesh.wall_atlas import build_atlas, export_atlas

MESH = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
35 0 1 0
13 0 0 0
42 3 1 0
21 1 0 0
$EndNodes
$Elements
2
10 2 2 6 1 13 21 35
15 2 2 6 1 21 42 35
$EndElements
"""
HEADER = (
    "step,time_s,region,node_a,node_b,node_c,area0_m2,area_m2,WSS_x_Pa,WSS_y_Pa,"
    "WSS_z_Pa,WSS_edge_Pa,WSS_cross_Pa,elapsed_s,TAWSS_Pa,OSI,OSI_defined,"
    "RRT_Pa_inv,RRT_finite,RRT_divergent\n"
)
A = "10,1,0,13,21,35,0.5,3,3,4,0,0,0,0.8,2,0.4,1,10,1,0\n"
B = "10,1,0,42,35,21,1.5,1,0,0,1,0,0,0.8,4,0.5,1,,0,1\n"
C = "10,1,0,35,13,21,0.5,1,0,3,4,0,0,0.8,1,0.1,1,9,1,0\n"
D = "10,1,0,21,35,42,1.5,1,0,0,0,0,0,0.8,0,,0,,0,0\n"


@unittest.skipUnless(find_spec("scipy"), "requires eonmesh[atlas]")
class WallAtlasTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mesh = self.root / "fluid.msh"
        self.mesh.write_text(MESH)
        self.rank0 = self.csv("rank0", A)
        self.rank1 = self.csv("rank1", B)
        self.wall = [self.rank1, self.rank0]
        self.other = self.csv("other", D + C)
        self.out = self.root / "atlas"

    def csv(self, name, content):
        path = self.root / f"{name}.csv"
        path.write_text(HEADER + content)
        return path

    def test_unequal_areas_missing_values_and_permuted_global_ids(self):
        d = build_atlas(self.mesh, self.wall, compare=[self.other])
        self.assertEqual(d["node_ids"], [13, 21, 35, 42])
        self.assertEqual(d["report"]["wall_tag"], 6)
        self.assertEqual(d["report"]["area0_m2"], 2)
        self.assertEqual(d["samples"][0]["WSS_Pa"], (5, 1))
        self.assertEqual(d["samples"][1]["OSI"], (0.1, None))
        m = d["report"]["metrics"]
        self.assertEqual(m["TAWSS_Pa"]["mean"], [3.5, 0.25])
        self.assertEqual(m["OSI"]["valid_fraction"], [1, 0.25])
        self.assertEqual(m["OSI"]["common_fraction"], 0.25)
        self.assertEqual(m["OSI"]["common_mean"], [0.4, 0.1])
        self.assertAlmostEqual(m["OSI"]["mean"][0], 0.475)
        self.assertAlmostEqual(m["OSI"]["delta"], 0.3)
        self.assertEqual(m["RRT_divergent_fraction"], [0.75, 0])
        self.assertEqual(m["RRT_Pa_inv"]["common_mean"], [10, 9])
        self.assertEqual(d, build_atlas(self.mesh, self.wall[::-1], compare=[self.other]))

    def test_no_common_coverage_is_null_not_zero(self):
        null = C.replace("0.1,1,9,1,0", ",0,,0,0")
        d = build_atlas(self.mesh, self.wall, compare=[self.csv("none", null + D)])
        m = d["report"]["metrics"]
        for name in ["OSI", "RRT_Pa_inv"]:
            self.assertEqual(m[name]["common_fraction"], 0)
            self.assertEqual(m[name]["common_mean"], [None, None])
            self.assertIsNone(m[name]["delta"])
        json.dumps(d, allow_nan=False)

    def test_partial_duplicate_rank_and_reference_mismatch(self):
        for wall, message in [
            ([self.rank0], "complete single wall"),
            (self.wall * 2, "duplicate wall"),
            ([self.csv("area", A.replace("0.5,3", "0.6,3") + B)], "area0_m2 mismatch"),
            ([self.csv("face", A.replace("13,21", "999,21") + B)], "missing"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                export_atlas(self.mesh, wall, self.out)
            self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "single wall"):
            build_atlas(self.mesh, self.wall, wall_tag=8)

    def test_invalid_metrics_are_rejected(self):
        for token, bad in [
            ("0.4,1", "0.6,1"), ("0.4,1", "0.4,0"), ("0.4,1", ",1"),
            ("0.4,1", "nan,1"), ("10,1,0\n", "10,1,1\n"), ("0.8,2", "0.8,-1"),
            ("3,4,0", "inf,4,0"), ("0.8,2", "0.8,"), ("0.8,2", "0,2"),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_atlas(self.mesh, [self.csv("bad", A.replace(token, bad) + B)])

    def test_step_selection_and_alignment(self):
        both = self.csv("two", A + B + (A + B).replace("10,1,0,", "11,1.1,0,"))
        with self.assertRaisesRegex(ValueError, "multiple steps"):
            build_atlas(self.mesh, [both])
        d = build_atlas(self.mesh, [both], step=11)
        self.assertEqual(d["samples"][0]["time_s"], 1.1)
        with self.assertRaisesRegex(ValueError, "no wall records"):
            build_atlas(self.mesh, [both], step=12)
        for source, target in [("0.8,", "0.9,"), ("10,1,0,", "10,1.2,0,"),
                               ("10,1,0,", "10,1,3,"), ("1.5,1", "1.6,1")]:
            other = self.csv("mismatch", (C + D).replace(source, target))
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "comparison"):
                build_atlas(self.mesh, self.wall, compare=[other])

    def test_cli_offline_export_and_no_clobber(self):
        anatomy = self.root / "anatomy.json"
        anatomy.write_text(json.dumps({"regions": ["ascending"]}))
        args = ["wall-atlas", str(self.mesh), "--wall", *map(str, self.wall), "--compare",
                str(self.other), "--anatomy", str(anatomy), "--wall-tag", "6", "--label",
                "</script><script>alert(1)</script>", "-o", str(self.out)]
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(args), 0)
        self.assertEqual(json.loads(stdout.getvalue())["faces"], 2)
        payload = (self.out / "atlas.json").read_text(encoding="utf-8")
        d = json.loads(payload)
        self.assertEqual(d["report"]["regions"][0]["name"], "ascending")
        html = (self.out / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="payload"', html)
        self.assertNotIn("__ATLAS_JSON__", html)
        self.assertNotIn("<script>alert(1)", html)
        self.assertNotIn("script src=", html)
        with (self.out / "faces.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        for i, row in enumerate(rows):
            for j, s in enumerate("abc"):
                self.assertEqual(int(row["node_" + s]), d["node_ids"][d["triangles"][i][j]])
                for k, axis in enumerate("uv"):
                    self.assertEqual(float(row[f"{axis}_{s}_m"]), d["uv_m"][i][j][k])
        self.assertAlmostEqual(float(rows[0]["delta_OSI"]), 0.3)
        self.assertEqual(rows[1]["B_OSI"], "")
        self.assertEqual(rows[1]["delta_OSI"], "")
        self.assertEqual(rows[1]["A_RRT_divergent"], "1")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(args), 1)
        self.assertEqual((self.out / "atlas.json").read_text(encoding="utf-8"), payload)

    def test_zero_window_and_missing_region(self):
        zero = D.replace("0.8,0,", "0,,")
        csv_path = self.csv("initial", zero + zero.replace("21,35,42,1.5", "13,21,35,0.5"))
        d = build_atlas(self.mesh, [csv_path])
        self.assertEqual(d["samples"][0]["TAWSS_Pa"], (None, None))
        self.assertEqual(d["report"]["metrics"]["WSS_Pa"]["mean"], [0.0])
        region = self.root / "anatomy.json"
        region.write_text('{"regions": []}')
        with self.assertRaisesRegex(ValueError, "cover"):
            build_atlas(self.mesh, [csv_path], anatomy=region)

    def test_vtu_private_corners_and_finite_support(self):
        import meshio
        import numpy as np

        export_atlas(self.mesh, self.wall, self.out, compare=[self.other], vtu=True)
        model = meshio.read(self.out / "atlas.vtu")
        self.assertEqual(model.points.shape, (6, 3))
        self.assertNotIn("A_OSI", model.point_data)
        np.testing.assert_array_equal(model.point_data["A_TAWSS_Pa"], [2, 2, 2, 4, 4, 4])
        np.testing.assert_array_equal(model.point_data["delta_TAWSS_Pa"], [1, 1, 1, 4, 4, 4])
        np.testing.assert_array_equal(model.get_cell_data("face", "triangle"), [0, 1])
        np.testing.assert_array_equal(model.get_cell_data("area0_m2", "triangle"), [0.5, 1.5])
        self.assertEqual(len(np.unique(model.get_cells_type("triangle"))), 6)
        for field in ("OSI", "RRT_Pa_inv"):
            subset = meshio.read(self.out / f"valid_{field}.vtu")
            self.assertEqual(len(subset.points), 3)
            np.testing.assert_array_equal(subset.get_cell_data("face", "triangle"), [0])
            np.testing.assert_allclose(subset.points, model.points[:3])
            self.assertIn("delta_" + field, subset.point_data)
            for data in subset.point_data.values():
                self.assertTrue(np.isfinite(data).all())
