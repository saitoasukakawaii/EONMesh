"""Curved interpolation, Tet4/Tet10 common faces and workbench replay."""

import csv
import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from eonmesh import adaptive_tet10 as order
from eonmesh import cli, order_report
from eonmesh import workbench_tools as tools
from eonmesh.bundle import build
from eonmesh.order_plot import _grid, shell
from eonmesh.quality import analyze
from eonmesh.schema import EXTERIOR, WALL, load_json
from eonmesh.tube import generate
from eonmesh.viewer import EXAMPLES, PRESETS, figure


class GeometryTests(unittest.TestCase):
    def test_report_and_spreadsheet_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest, report = [Path(tmp) / x for x in ("source", "order", "report")]
            build(EXAMPLES / "regrid-tube.json", src)
            row = order.export(src, load_json(EXAMPLES / "adaptive-order.json"), dest)
            inputs = [str(src), str(dest)]
            self.assertEqual(cli.main(["adaptive-tet10-report", *inputs, "-o", str(report)]), 0)
            self.assertEqual(cli.main(["adaptive-tet10-report-check", *inputs, str(report)]), 0)
            page = (report / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("https://", page)
            payload = json.loads(page.split('id="dataset">', 1)[1].split("</script>")[0])
            with (report / "faces.csv").open(encoding="utf-8", newline="") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), row["surface_bound"]["wall_faces"])
            self.assertEqual(len(records), len(payload["rows"]))
            for face, record in zip(payload["rows"], records, strict=True):
                self.assertEqual(face["id"], int(record["SourceFaceID"]))
                self.assertEqual(face["upper"], float(record["UpperBound_um"]))
                self.assertAlmostEqual(sum(face["bary"]), 1)
                self.assertLessEqual(face["witness"], face["upper"])
                self.assertLessEqual(face["upper"], payload["limit"])
            for name in ("index.html", "faces.csv"):
                path = report / name
                content = path.read_bytes()
                path.write_bytes(content + b"extra")
                with self.assertRaisesRegex(ValueError, "report differs"):
                    order_report.generate(src, dest, report, check=True)
                path.write_bytes(content)
            (dest / "order.json").write_text("{}")
            with self.assertRaises((KeyError, ValueError)):
                order_report.generate(src, dest, report, check=True)

    def test_parametric_grid_keeps_only_perimeter_edges(self):
        for n in (2, 3, 4, 5, 6):
            weights, tri, lines = _grid(n)
            self.assertEqual(len(tri), n * n)
            self.assertEqual(len(lines), 3 * n)
            self.assertEqual(len(np.unique(lines.ravel())), 3 * n)
            np.testing.assert_allclose(weights.sum(axis=1), 1)
            p = weights @ np.array(
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
            )
            a, b, c = p[tri.T]
            area = np.linalg.det(np.stack([b - a, c - a], axis=1))
            np.testing.assert_allclose(area, 1 / (n * n))
            for mid in p[lines].mean(axis=1):
                self.assertTrue(np.min([abs(mid[0]), abs(mid[1]), abs(mid.sum() - 1)]) < 1e-13)

    def test_common_transition_removed_before_curve_sampling(self):
        p = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        )
        t = np.array([[0, 1, 2, 3], [1, 0, 2, 4]])
        target = [0.53, 0.01, 0.5]
        v, s, _, _ = order.elevate(
            p, t, [10, 10], [3] * 6, [[1, 3]], [target], {"max_chord_error_m": 0.01}
        )
        result = dict(mesh=v, order_boundary=s)
        x, tri, val, lines, labels, w = shell(result, "GeometryOrder", 2, 1)
        self.assertIsNone(w)
        self.assertEqual(len(tri), 3 * 36 + 3)
        self.assertEqual((val == 1).sum(), 3)
        self.assertEqual(len(lines), 3 * 18 + 9)
        self.assertFalse((x[tri][:, :, 2] == 0.0).all(axis=1).any())
        self.assertTrue((x == target).all(axis=1).any())
        self.assertTrue(np.array_equal(labels[tri[:, 0], 1], val))
        x, tri, val, *_ = shell(result, "GeometryOrder", 2, 0.5)
        self.assertEqual(len(tri), 4)
        self.assertTrue((val == 1).all())
        self.assertEqual(len(shell(result, "GeometryOrder", 2, 0.0)[1]), 0)

    def test_tube_wall_filter_point_and_fields(self):
        cfg = load_json(EXAMPLES / "wcn-fsi.json")["geometry"]
        p, t, r, labels = generate(cfg, 0.001)
        a = analyze(p, t, r)
        tags = np.array(
            [
                3 if n >= 0 else labels[tuple(sorted(f))]
                for f, n in zip(a.faces, a.neighbors, strict=True)
            ]
        )
        e, y, ref = order._tube_targets(p, a, tags, 0.001, cfg)
        opts = load_json(EXAMPLES / "adaptive-wall-bound.json")
        v, s, _, rep = order.elevate(p, t, r, tags, e, y, dict(opts, iterations=0), reference=ref)
        data = dict(mesh=v, order_boundary=s, line=None)
        b = rep["surface_bound"]
        for tag in (None, WALL, EXTERIOR):
            data["wall_tag"] = tag
            x, tri, val, edges, custom, peak = shell(data, "ErrorUpperBound_um", 2, 1.0)
            faces = np.unique(custom[:, 0]).astype(int)
            if tag is None:
                self.assertEqual(len(faces), b["wall_faces"])
                self.assertEqual(peak[1], b["witness_face"])
                self.assertAlmostEqual(val.max(), b["max_upper_bound_m"] * 1e6)
            else:
                self.assertTrue((tags[faces] == tag).all())
            q = peak[2]
            self.assertAlmostEqual(
                abs(np.linalg.norm(q[1:]) - ref(q[0], tags[peak[1]])) * 1e6, peak[0]
            )
        if find_spec("plotly"):
            for field in tools.ORDER_FIELDS.values():
                chart = figure(data, field, 2, 1)
                self.assertGreaterEqual(len(chart.data), 2)
                self.assertIn("customdata", chart.data[0].hovertemplate)

    @unittest.skipUnless(
        find_spec("streamlit") and find_spec("plotly"), "requires workbench extras"
    )
    def test_verified_workbench_surface_and_volume(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(EXAMPLES.parent / "eonmesh" / "gui.py"), default_timeout=150
        ).run()
        sample = next(k for k, v in PRESETS.items() if v == "wcn-fsi")
        app.sidebar.selectbox[0].select(sample).run()
        app.sidebar.button[1].click().run()
        app.selectbox(key="mesh-tool-wcn-fsi").select(tools.ACTIONS["adaptive-tet10"][0]).run()
        app.button(key="process-mesh").click().run()
        self.assertFalse(list(app.error) + list(app.exception))
        self.assertEqual(len(app.get("plotly_chart")), 2)
        self.assertEqual(next(c for c in app.metric if c.label == "Tet10").value, "600")
        result = app.session_state["processed"][1]
        with ZipFile(io.BytesIO(result["zip"])) as z:
            self.assertIn("wall-report/index.html", z.namelist())
            self.assertIn("wall-report/faces.csv", z.namelist())
            for name in ("volume.vtu", "boundaries.vtu", "constraints.npz", "order.json"):
                self.assertIn("adaptive-tet10/" + name, z.namelist())
        next(r for r in app.radio if r.label == "壁面范围").set_value("流固界面").run()
        app.slider(key="processed-fraction").set_value(100).run()
        next(c for c in app.selectbox if c.label == "结果着色").select("体网格 · 几何阶次").run()
        self.assertFalse(list(app.error) + list(app.exception))
        self.assertEqual(len(app.get("plotly_chart")), 2)
        self.assertFalse(any(r.label == "壁面范围" for r in app.radio))
        if find_spec("scipy"):
            app.checkbox(key="order-fe").check().run()
            self.assertFalse(any(c.label == "Tet10" for c in app.metric))
            app.button(key="process-mesh").click().run()
            self.assertFalse(list(app.error) + list(app.exception))
            result = app.session_state["processed"][1]
            with ZipFile(io.BytesIO(result["zip"])) as z:
                for name in tools.FE_TRIALS:
                    self.assertIn(name + "/operators.npz", z.namelist())
                    self.assertIn(name + "/patch.vtu", z.namelist())
                    self.assertEqual(result["reports"][name]["unresolved_quadrature"], 0)
            a, b = result["fe_mesh"].values()
            np.testing.assert_array_equal(a.points, b.points)
            self.assertFalse(np.array_equal(a.point_data["Poisson"], b.point_data["Poisson"]))
            next(c for c in app.selectbox if c.label == "结果着色").select(
                "体网格 · 试验解均方根误差"
            ).run()
            next(c for c in app.radio if c.label == "试验场插值").set_value("全域一阶插值").run()
            self.assertFalse(list(app.error) + list(app.exception))
            self.assertEqual(len(app.get("plotly_chart")), 2)
