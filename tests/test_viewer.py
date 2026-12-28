import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from eonmesh.bundle import check
from eonmesh.viewer import EXAMPLES, PRESETS, _clip, _shell, figure, run


class ViewerTests(unittest.TestCase):
    def test_examples_available_and_file_handling(self):
        for name in PRESETS.values():
            self.assertTrue((EXAMPLES / (name + ".json")).is_file())
        cfg = json.loads((EXAMPLES / "surface-fsi.json").read_text())
        for path in ("../another.obj", "/tmp/x.stl", "other.ply", "C:\\x.stl"):
            cfg["geometry"]["path"] = path
            with self.assertRaises(ValueError):
                run(json.dumps(cfg))

    def test_mixed_view_and_archive(self):
        result = run((EXAMPLES / "hybrid.json").read_text())
        vertices, faces, regions = _shell(result["mesh"], 2, 0.5, "RegionID")
        self.assertSetEqual(set(regions), {10, 20})
        self.assertGreater(len(faces), 100)
        self.assertLess(faces.max(), len(vertices))
        self.assertEqual(len(faces), len(np.unique(np.sort(faces, axis=1), axis=0)))
        with tempfile.TemporaryDirectory() as tmp, ZipFile(io.BytesIO(result["zip"])) as z:
            self.assertIsNone(z.testzip())
            z.extractall(tmp)
            self.assertEqual(check(tmp), result["summary"])
        if find_spec("vtkmodules"):
            xyz, tris, labels = _clip(result["zip"], 2, 0.5, "RegionID")
            self.assertSetEqual(set(labels), {10, 20})
            self.assertAlmostEqual(float(xyz[tris, 2].max()), 0, places=10)
            self.assertEqual(len(tris), len(labels))
        if find_spec("plotly"):
            for f in ("RegionID", "BoundaryID", "MinJacobian_m3"):
                self.assertGreater(len(figure(result, f).data), 1)

    @unittest.skipUnless(
        find_spec("scipy") and find_spec("vtkmodules"), "install dissection and vtk"
    )
    def test_plane_through_flap_and_both_tears(self):
        data = run((EXAMPLES / "dissection.json").read_text())
        points, faces, labels = _clip(data["zip"], 2, 0.5, "AnatomyID")
        xyz = points[faces] * 1000
        plane = (np.abs(xyz[:, :, 2]) < 1.0e-10).all(axis=1)
        a, b, c = xyz.transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        self.assertAlmostEqual(area[plane].sum(), 80 * 23, delta=0.003)
        self.assertAlmostEqual(area[plane & (labels == 5)].sum(), 8 + 6, delta=0.003)

    @unittest.skipUnless(all(find_spec(p) for p in ("streamlit","plotly","igl","tetgen")),
                         "requires GUI and surface extras")
    def test_cae_templates(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "eonmesh/gui.py"), default_timeout=90
        ).run()
        for name in ("smooth-fsi", "resolution-fsi"):
            title = next(label for label, key in PRESETS.items() if key == name)
            app.sidebar.selectbox[0].select(title).run()
            app.sidebar.button[1].click().run()
            self.assertFalse(list(app.exception) + list(app.error))
            metrics = {metric.label: metric.value for metric in app.metric}
            self.assertGreater(int(metrics["移动节点"].replace(",", "")), 0)
        self.assertIn("达标壁面占比", metrics)
        self.assertIn("最小法向首层高度", metrics)

    @unittest.skipUnless(find_spec("streamlit") and find_spec("plotly"), "install eonmesh[gui]")
    def test_application(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "eonmesh/gui.py"), default_timeout=60
        ).run()
        self.assertFalse(list(app.exception) + list(app.error))
        self.assertEqual(len(app.get("plotly_chart")), 1)
        if find_spec("gmsh") and find_spec("scipy"):
            default = ("Gmsh 5 + TetGen · 分层 FSI" if find_spec("tetgen") and find_spec("igl")
                       else "非结构四面体 · 分层 FSI")
            self.assertEqual(app.sidebar.selectbox[0].value, default)
            self.assertIn("流体核心与分层", app.main.selectbox[0].options)
            self.assertGreater(int(app.metric[1].value.replace(",", "")), 0)
            import gmsh

            if gmsh.GMSH_API_VERSION_MAJOR >= 5:
                app.sidebar.selectbox[1].select("并行 Delaunay · Gmsh 5").run()
                app.sidebar.number_input[0].set_value(2)
                app.sidebar.button[1].click().run()
                self.assertFalse(list(app.exception) + list(app.error))
                self.assertTrue(any("设置 2 线程" in x.value for x in app.caption))
                if all(find_spec(k) for k in ("vtkmodules", "skimage", "igl", "tetgen")):
                    app.sidebar.selectbox[0].select("分叉 FSI · 中心线加密与棱柱层").run()
                    app.sidebar.selectbox[1].select("并行 Delaunay · Gmsh 5").run()
                    app.sidebar.button[1].click().run()
                    self.assertFalse(list(app.exception) + list(app.error))
                    self.assertTrue(any("棱柱层质量" in x.value for x in app.markdown))
            app.sidebar.selectbox[0].select("变径管 · FSI").run()
            app.sidebar.button[1].click().run()
            self.assertFalse(list(app.exception) + list(app.error))
        self.assertEqual(app.metric[1].value, "49,920")
        app.sidebar.selectbox[0].select("直管 · CFD").run()
        self.assertFalse(app.metric)
        app.sidebar.button[1].click().run()
        self.assertFalse(list(app.exception) + list(app.error))
        self.assertEqual(app.metric[1].value, "12,600")
        app.sidebar.text_area[0].set_value("{").run()
        app.sidebar.button[1].click().run()
        self.assertTrue(app.error)
        self.assertFalse(app.metric)
