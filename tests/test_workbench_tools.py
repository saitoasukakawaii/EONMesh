import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import meshio
import numpy as np

from eonmesh import workbench_tools as tools
from eonmesh.viewer import EXAMPLES, PRESETS, _poly_shell, _shell, run

SCI = find_spec("scipy") and find_spec("igl")


def short():
    return run((EXAMPLES / "regrid-tube.json").read_text())


class ProcessTests(unittest.TestCase):
    def test_untrusted_paths_and_invalid_controls(self):
        for path in ("/case.json", "x/../foo", "x//foo", "C:\\x"):
            archive = io.BytesIO()
            with ZipFile(archive, "w") as z:
                z.writestr(path, "no")
            with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
                tools._unpack(archive.getvalue(), Path(d) / "mesh")
        data = short()
        for cmd, cfg in (
            ("build", "{}"),
            ("dual-poly", '{"split_nonconvex": 2}'),
            ("mixed-fe", '{"solve":true,"solve":false}'),
        ):
            with self.assertRaises(ValueError):
                tools.process(data, cmd, cfg)
        with self.assertRaises(ValueError):
            tools.process(data, "improve-tet", "{}", True)

    def test_hex_pyramid_transition_has_no_diagonal_edges(self):
        from eonmesh.mixed_basis import REFERENCE

        p = np.vstack((REFERENCE["hexahedron"], [0.5, 0.5, 2]))
        mesh = meshio.Mesh(
            p,
            [("hexahedron", [[0, 1, 2, 3, 4, 5, 6, 7]]), ("pyramid", [[4, 5, 6, 7, 8]])],
            cell_data={"RegionID": [np.array([10]), np.array([20])]},
        )
        for fraction, n, edges in [(0.5, 12, 12), (1.0, 14, 16)]:
            x, tri, values, pairs = _shell(mesh, 2, fraction, "RegionID", with_edges=True)
            self.assertEqual(len(tri), n)
            self.assertEqual(len(values), n)
            self.assertEqual(len(np.unique(np.sort(pairs, axis=1), axis=0)), edges)
            self.assertLess(pairs.max(), len(x))

    @unittest.skipUnless(SCI, "requires libigl and SciPy")
    def test_polyhedra_show_only_exposed_faces_and_positive_volume(self):
        data = short()
        for cmd in ("dual-poly", "cut-volume"):
            product = tools.process(data, cmd, json.dumps(tools.defaults(data, cmd)))
            poly = product["polyhedra"]
            for fraction in (0.45, 1):
                x, f, v, edges = _poly_shell(poly, 0, fraction, "Volume_m3")
                a, b, c = x[f.T]
                signed = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
                xyz = poly["points"][:, 0]
                mask = poly["centroids"][:, 0] <= xyz.min() + np.ptp(xyz) * fraction
                self.assertAlmostEqual(signed / poly["volumes"][mask].sum(), 1, places=10)
                self.assertLess(edges.max(), len(poly["points"]))
                self.assertTrue(np.all(v > 0))
                self.assertEqual(len(v), len(f))

    @unittest.skipUnless(SCI, "requires libigl and SciPy")
    def test_chain_verified_and_original_unchanged(self):
        data = short()
        source = data["zip"]
        cfg = json.dumps(tools.defaults(data, "advance-tet"))
        out = tools.process(data, "advance-tet", cfg, True)
        self.assertEqual(source, data["zip"])
        self.assertEqual(out["reports"]["recombine"]["full_face_coverage"], 1)
        self.assertEqual(out["reports"]["mixed-fe"]["unresolved_quadrature"], 0)
        with ZipFile(io.BytesIO(out["zip"])) as z:
            self.assertIsNone(z.testzip())
            self.assertIn("recombine/volume.vtu", z.namelist())
            self.assertIn("advance-tet/mesh/manifest.json", z.namelist())
            self.assertIn("mixed-fe/operators.npz", z.namelist())

    @unittest.skipUnless(
        SCI and find_spec("streamlit") and find_spec("plotly"), "requires GUI, libigl and SciPy"
    )
    def test_workbench_hides_stale_preview(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "eonmesh/gui.py"
        app = AppTest.from_file(str(path), default_timeout=90).run()
        title = next(k for k, v in PRESETS.items() if v == "regrid-tube")
        app.sidebar.selectbox[0].select(title).run()
        app.sidebar.button[1].click().run()
        app.selectbox(key="mesh-tool-regrid-tube").select(tools.ACTIONS["cut-volume"][0]).run()
        app.button(key="process-mesh").click().run()
        self.assertFalse(list(app.error) + list(app.exception))
        self.assertEqual(len(app.get("plotly_chart")), 2)
        self.assertTrue(any(k.label == "多面体" for k in app.metric))
        app.main.text_area[0].set_value("{").run()
        self.assertEqual(len(app.get("plotly_chart")), 1)
        app.button(key="process-mesh").click().run()
        self.assertTrue(app.error)
        self.assertFalse(app.exception)
