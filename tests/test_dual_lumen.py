"""End-to-end checks of declared flow connectivity and independent port surfaces."""

import io
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from eonmesh import (
    ale_regrid,
    coarsen_bundle,
    dual_poly,
    image_samples,
    image_tet,
    layer_insertion,
    subdivide_bundle,
    tet_improve,
    tet_march,
    topology,
    transform,
)
from eonmesh.bundle import _write_json, build, check
from eonmesh.partition import _load
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.surface_layers import port_geometry

EXAMPLES = Path(__file__).parents[1] / "examples"
SURFACE = find_spec("scipy") and find_spec("igl")


def two_channels(root):
    """Two 1 mm² bores with a 0.5 mm septum in a single cuboid."""
    z, y, x = np.indices((5, 8, 4))
    p = np.column_stack((x.ravel() * 0.6, y.ravel() * 0.5, z.ravel() * 0.5))
    nodes = np.arange(len(p)).reshape(z.shape)
    boxes = np.stack(
        [
            nodes[k : k + 4, j : j + 7, i : i + 3]
            for k in range(2)
            for j in range(2)
            for i in range(2)
        ],
        axis=-1,
    ).reshape(-1, 8)
    diagonal = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]
    t = boxes[:, diagonal].reshape(-1, 4)
    _, y, z = p[t].mean(axis=1).T
    fluid = (z > 0.5) & (z < 1.5) & (((y > 0.5) & (y < 1.5)) | ((y > 2) & (y < 3)))
    r = np.where(fluid, 10, 20)
    a = analyze(p, t, r)
    outside = a.neighbors < 0
    f = a.faces[outside]
    face = p[f, 0]
    code = np.where((face == 0).all(axis=1), 1, np.where((face == p[:, 0].max()).all(axis=1), 2, 4))
    tags = np.where(fluid[a.owners[outside]], code, 10 + code)
    np.savez_compressed(
        root / "data.npz",
        format=1,
        points=p,
        cells=t,
        regions=r,
        exterior_faces=f,
        exterior_tags=tags,
    )
    recipe = dict(
        version=1, units="mm", geometry=dict(type="tet_mesh", path="data.npz", fluid_components=2)
    )
    _write_json(root / "input.json", recipe)
    build(root / "input.json", root / "source")
    return root / "source"


class LumenTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = two_channels(self.root)

    def channels(self, source):
        row = topology.audit_bundle(source)
        self.assertTrue(row["strict_pass"])
        self.assertEqual(row["domains"]["solid"]["components"], 1)
        lumens = row["domains"]["fluid"]["channels"]
        self.assertEqual(len(lumens), 2)
        for channel in lumens:
            self.assertTrue(channel["strict_pass"])
            self.assertAlmostEqual(channel["volume_m3"] * 1e9, 1.8)
            for tag, area in (("1", 1), ("2", 1), ("3", 7.2)):
                self.assertAlmostEqual(channel["patches"][tag]["area_m2"] * 1e6, area)
            self.assertGreater(channel["min_mean_ratio"], 0)
        self.assertLess(
            lumens[0]["patches"]["1"]["centroid_m"][1], lumens[1]["patches"]["1"]["centroid_m"][1]
        )

    def test_no_implicit_exemption(self):
        self.channels(self.source)
        recipe = load_json(self.root / "input.json")
        for count in (None, 1, True, 2.0, 3):
            g = dict(recipe["geometry"])
            g.pop("fluid_components")
            if count is not None:
                g["fluid_components"] = count
            _write_json(self.root / "bad.json", dict(recipe, geometry=g))
            with self.subTest(count=count), self.assertRaises(ValueError):
                build(self.root / "bad.json", self.root / "bad")
            self.assertFalse((self.root / "bad").exists())

    def test_replay_and_continuation(self):
        source = self.source
        for name, export, verify in [
            (
                "split",
                lambda s, d: subdivide_bundle.export(s, dict(method="longest"), d),
                subdivide_bundle.verify,
            ),
            (
                "flip",
                lambda s, d: transform.transform(s, d, "flips", dict(target=0.1)),
                transform.verify,
            ),
            ("coarse", lambda s, d: coarsen_bundle.export(s, d, {}), coarsen_bundle.verify),
        ]:
            dest = self.root / name
            row = export(source, dest)
            self.assertEqual(row, verify(source, dest))
            self.channels(dest / "mesh")
            original = load_json(dest / "recipe.json")
            _write_json(
                dest / "recipe.json",
                dict(original, geometry=dict(original["geometry"], fluid_components=1)),
            )
            with self.assertRaisesRegex(ValueError, "recipe"):
                verify(source, dest)
            _write_json(dest / "recipe.json", original)
            source = dest / "mesh"

    def test_compact_integer_inputs_are_widened_on_disk(self):
        from eonmesh.derived import verify_tet, write_tet

        p, t, r, _, tags, _ = _load(self.source)
        c, regions, labels = (a.astype(np.int32) for a in (t, r, tags))
        dest = self.root / "compact"
        write_tet(dest, p, c, regions, analyze(p, c, regions), labels, fluid_components=2)
        verify_tet(dest, (p, t, r, tags), fluid_components=2)
        with np.load(dest / "mesh.npz") as z:
            for key in ("cells", "exterior_faces", "exterior_tags", "regions"):
                self.assertEqual(z[key].dtype, np.int64)

    @unittest.skipUnless(SURFACE, "requires SciPy and libigl")
    def test_layers_and_march(self):
        opts = dict(boundary_layer=dict(layers=2, thickness=0.00005))
        regular = self.root / "layers"
        layer_insertion.export(self.source, opts, regular)
        check(regular)
        self.channels(regular)
        march = self.root / "march"
        record = tet_march.export(self.source, dict(opts, priority_passes=0), march)
        self.assertEqual(record, tet_march.verify(self.source, march))
        self.channels(march / "mesh")

    @unittest.skipUnless(SURFACE, "requires SciPy and libigl")
    def test_core_optimization_and_dual(self):
        dest = self.root / "improve"
        record = tet_improve.export(self.source, dict(target=0.1), dest)
        self.assertEqual(record, tet_improve.verify(self.source, dest))
        self.channels(dest / "mesh")
        dual = self.root / "poly"
        fields = self.root / "fields.npz"
        p, t, r, a, tags, _ = _load(dest / "mesh")
        np.savez(fields, nodal=p, cell_density=r)
        record = dual_poly.export(dest / "mesh", {}, dual, fields)
        self.assertEqual(record, dual_poly.verify(dest / "mesh", dual, fields))

    @unittest.skipUnless(SURFACE, "requires SciPy and libigl")
    def test_ale_continuation(self):
        motion = self.root / "motion.npz"
        p, _, _, a, _, _ = _load(self.source)
        ids = np.unique(a.faces)
        np.savez(motion, node_ids=ids, displacement_m=np.zeros((1, len(ids), 3)))
        source = self.source
        for i in range(2):
            dest = self.root / str(i)
            result = ale_regrid.export(source, motion, {}, dest)
            self.assertEqual(result, ale_regrid.verify(source, motion, dest))
            self.channels(dest / "mesh")
            source = dest

    def test_pinched_vertex_and_independent_planar_ports(self):
        faces = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
        both = np.vstack((faces, np.array([0, 4, 5, 6])[faces]))
        self.assertEqual(topology._pinches(both, 7), 1)
        self.assertEqual(topology._pinches(faces, 4), 0)
        p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0], [2, 0, 1]])
        caps = np.arange(6).reshape(2, 3)
        planes, _ = port_geometry(p, caps, np.ones(2, int), np.arange(6))
        self.assertEqual(len(planes), 2)
        self.assertAlmostEqual(np.dot(planes[0][1], planes[1][1]), 0)

    @unittest.skipUnless(SURFACE, "requires SciPy and libigl")
    def test_workbench_and_image_replay(self):
        from eonmesh.image_gui import run

        cfg = load_json(EXAMPLES / "image-dual.json")
        data = image_samples.dual_lumen()
        buf = io.BytesIO()
        np.savez(buf, **data)
        product = run(buf.getvalue(), (EXAMPLES / "image-dual.json").read_text())
        with ZipFile(io.BytesIO(product["zip"])) as z:
            self.assertIn("mesh/interface.csv", z.namelist())
        row = product["report"]
        self.assertEqual(len(row["flow"]["channels"]), 2)
        for channel in row["flow"]["channels"]:
            self.assertAlmostEqual(channel["volume_m3"] * 1.0e9, 19.2)
        data["labels_zyx"][2:4, 5, 3:5] = 1
        with self.assertRaisesRegex(ValueError, "two separate"):
            image_tet.generate(**data, options=cfg)
        for change in (dict(solid=[]), dict(fluid_components=True), dict(outlets={"x+": 100})):
            with self.assertRaises(ValueError):
                image_tet.settings(dict(cfg, flow=dict(cfg["flow"], **change)))

    @unittest.skipUnless(SURFACE and find_spec("streamlit") and find_spec("plotly"), "image GUI")
    def test_workbench_channel_table_clears_on_settings_change(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(EXAMPLES.parent / "eonmesh/gui.py"), default_timeout=90).run()
        app.toggle(key="image-mode").set_value(True).run()
        app.selectbox(key="image-select").select("独立双腔 · 连续隔膜").run()
        app.button(key="image-submit").click().run()
        self.assertFalse(list(app.error) + list(app.exception))
        table = next(item.value for item in app.dataframe if "流道" in item.value.columns)
        self.assertEqual(table["流道"].tolist(), [1, 2])
        np.testing.assert_allclose(table["体积 (mm³)"], [19.2, 19.2])
        np.testing.assert_allclose(table["入口 (mm²)"], [4.0, 4.0])
        app.text_area(key="image-raw-image-dual").set_value("{}").run()
        self.assertFalse(any("流道" in item.value.columns for item in app.dataframe))
