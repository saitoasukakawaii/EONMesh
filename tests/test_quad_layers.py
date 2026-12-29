"""Conforming quad/tri layers, source wall identities and independent patch assembly."""

import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import meshio
import numpy as np

from eonmesh import bundle, mixed_fe, quad_columns, quad_layers, quad_surface, topology
from eonmesh import workbench_tools as tools
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.schema import load_json
from eonmesh.viewer import EXAMPLES, PRESETS, _shell, run
from tests.test_dual_lumen import two_channels

LAYERS = find_spec("scipy") and find_spec("igl")


class PairTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        self.f = np.array([[0, 1, 2], [2, 3, 0]])
        self.cfg = quad_surface.settings({})

    def test_corner_quality_orientation_and_protected_edges(self):
        trial, total = quad_surface.candidates(self.p, self.f, self.cfg)
        self.assertEqual(total, 1)
        self.assertEqual(trial.quality[0], 1)
        self.assertEqual(trial.warp[0], 0)
        np.testing.assert_array_equal(np.sort(trial.quads[0, ::2]), [0, 2])
        self.assertEqual(
            len(
                quad_surface.candidates(self.p, self.f, dict(self.cfg, protected_edges=[[0, 2]]))[
                    0
                ].faces
            ),
            0,
        )
        p = self.p.copy()
        p[3, 2] = 1
        self.assertEqual(len(quad_surface.candidates(p, self.f, self.cfg)[0].faces), 0)
        p[3] = [0.8, 0.3, 0]
        self.assertEqual(len(quad_surface.candidates(p, self.f, self.cfg)[0].faces), 0)
        with self.assertRaisesRegex(ValueError, "orientation"):
            quad_surface.candidates(self.p, np.array([[0, 1, 2], [0, 3, 2]]), self.cfg)
        with self.assertRaisesRegex(ValueError, "not found"):
            quad_surface.candidates(self.p, self.f, dict(self.cfg, protected_edges=[[0, 8]]))
        for opt in (
            dict(protected_edges=[[0, 1], [1, 0]]),
            dict(max_warp_deg=91),
            dict(matching="try"),
            dict(min_quality=True),
            dict(max_pairs=0),
        ):
            with self.assertRaises(ValueError):
                quad_surface.settings(opt)

    def test_length_three_augmentation_recovers_missing_pair(self):
        pairs = np.array([[1, 2], [0, 1], [2, 3]])
        indices = quad_surface._augment(4, pairs, np.array([1.0, 0.7, 0.7]))
        np.testing.assert_array_equal(indices, [1, 2])

    def test_wall_spacing_cannot_hide_a_channel_behind_the_other(self):
        face = self.p[[0, 1, 2]]
        rings = [np.vstack((face + [0, 0, z], face + [2, 0, z * 0.5])) for z in (0.0, 0.5, 1.0)]
        p = np.vstack(rings)
        stack = np.array([[[0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11]]])
        stack = np.concatenate((stack, stack + 6))
        limits = dict(min_first_fraction=0.75, min_coverage=0.5)
        policy = dict(layers=2, thickness=1.0, wall_spacing=limits)
        with self.assertRaisesRegex(ValueError, "channel 2 spacing"):
            quad_layers._measure_spacing(p, stack, policy, np.array([1, 2]), np.array([0, 1]))

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy MILP")
    def test_odd_cycle_and_weight_tiebreak(self):
        pairs = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 4], [2, 5]])
        selected = quad_surface._optimal(6, pairs, np.array([1, 1, 1, 0.1, 0.1, 0.1]))
        np.testing.assert_array_equal(selected, [3, 4, 5])
        cycle = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        selected = quad_surface._optimal(4, cycle, np.array([1, 0.8, 0.1, 0.9]))
        np.testing.assert_array_equal(selected, [1, 3])

    def test_full_quad_and_original_diagonal_not_drawn(self):
        trial, _ = quad_surface.candidates(self.p, self.f, self.cfg)
        mesh = quad_surface.surface_view(self.p, self.f, trial, np.array([], dtype=int))
        _, faces, values, edges = _shell(mesh, 2, 1.0, "SurfaceNodes", with_edges=True)
        self.assertEqual(len(faces), 2)
        self.assertEqual(set(values), {4})
        self.assertEqual({tuple(sorted(row)) for row in edges}, {(0, 1), (1, 2), (2, 3), (0, 3)})

    def test_replay_and_infeasible_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "input"
            bundle.build(EXAMPLES / "regrid-tube.json", src)
            dest = root / "paired"
            row = quad_surface.export(src, dict(min_coverage=1.0), dest)
            self.assertEqual(row, quad_surface.verify(src, dest))
            self.assertEqual((row["quad4"], row["tri3"]), (12, 0))
            with np.load(dest / "pairs.npz") as z:
                self.assertEqual(set(z["paired"].ravel()), set(range(24)))
                protected = z["quads"][0, ::2].tolist()
            with self.assertRaisesRegex(ValueError, "coverage"):
                quad_surface.export(
                    src,
                    dict(min_coverage=1.0, protected_edges=[protected], min_quality=0.9),
                    root / "blocked",
                )
            self.assertFalse((root / "blocked").exists())

    def test_broken_column_and_unsupported_cap(self):
        columns = np.array([[[0, 1, 2, 3, 4, 5]], [[3, 5, 4, 6, 7, 8]]])
        with self.assertRaisesRegex(ValueError, "nonconsecutive"):
            quad_columns._grid(columns)
        with self.assertRaisesRegex(ValueError, "four layers"):
            quad_layers.settings(dict(boundary_layer=dict(thickness=0.01, layers=3)), True)
        base = load_json(EXAMPLES / "quad-branch.json")
        for extra in (
            dict(pairing={}),
            dict(front_style="unknown"),
            dict(min_subquad_quality=2),
            dict(min_subquad_quality=0.1, front_style="pair"),
        ):
            with self.assertRaises(ValueError):
                quad_layers.settings(dict(base, **extra), True)


@unittest.skipUnless(LAYERS, "requires SciPy and libigl")
class QuadLayerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = load_json(EXAMPLES / "quad-layers.json")
        self.src = self.root / "source"
        self.out = self.root / "out"

    def _check_patch(self, path):
        report = mixed_fe.export(
            path, load_json(EXAMPLES / "mixed-fe.json"), self.root / "assembly"
        )
        self.assertEqual(report, mixed_fe.verify(path, self.root / "assembly"))
        self.assertLess(report["relative_affine_error"], 1e-9)
        self.assertLess(report["flux_error"], 1e-9)
        self.assertEqual(report["unresolved_quadrature"], 0)
        return report

    def test_locked_wall_and_material_interface(self):
        bundle.build(EXAMPLES / "regrid-tube.json", self.src)
        row = quad_layers.export(self.src, self.cfg, self.out)
        self.assertEqual(row, quad_layers.verify(self.src, self.out))
        self.assertEqual(row["cells"], dict(tetra=228, wedge=24, pyramid=120, hexahedron=24))
        self.assertTrue(row["settings"]["preserve_wall"])
        self.assertAlmostEqual(row["spacing"]["max_growth"], 1.15)
        self.assertLess(max(v["relative_error"] for v in row["components"].values()), 1e-11)
        self.assertTrue(topology.audit_bundle(self.out / "mesh")["strict_pass"])
        p, _, _, a, tags, _ = _load(self.src)
        wall = a.faces[tags == 3]
        skin = meshio.read(self.out / "mixed/boundaries.vtu")
        restored = skin.get_cells_type("triangle")[
            skin.get_cell_data("BoundaryID", "triangle") == 3
        ]
        self.assertEqual(set(map(tuple, np.sort(wall))), set(map(tuple, np.sort(restored))))
        self.assertFalse((skin.get_cell_data("BoundaryID", "quad") == 3).any())
        np.testing.assert_array_equal(p[wall], skin.points[wall])
        body = self.out / "mixed/volume.vtu"
        mesh = meshio.read(body)
        self.assertEqual(len(mesh.get_cells_type("hexahedron")), 24)
        self.assertEqual(set(mesh.get_cell_data("Layer", "wedge")), {1})
        self.assertEqual(set(mesh.get_cell_data("Layer", "hexahedron")), {3, 4})
        fe = self._check_patch(body)
        self.assertGreater(fe["transitions"]["hexahedron/pyramid"], 0)
        self.assertGreater(fe["transitions"]["pyramid/tetra"], 0)
        self.assertGreater(fe["transitions"]["tetra/wedge"], 0)

    def test_planar_cfd_surface_and_explicit_feature_have_mixed_coverage(self):
        spec = load_json(EXAMPLES / "regrid-tube.json")
        for station in spec["geometry"]["stations"]:
            del station["thickness"]
        _write_json(self.root / "fluid.json", spec)
        bundle.build(self.root / "fluid.json", self.src)
        quad_surface.export(self.src, {}, self.root / "pairs")
        with np.load(self.root / "pairs/pairs.npz") as z:
            edge = z["quads"][0, ::2].tolist()
        self.cfg.update(tet_companion=False, boundary_layer=dict(layers=2, thickness=0.00007))
        self.cfg["pairing"].update(protected_edges=[edge], min_quality=0.9)
        row = quad_layers.export(self.src, self.cfg, self.out)
        self.assertEqual(row, quad_layers.verify(self.src, self.out))
        self.assertFalse((self.out / "mesh").exists())
        self.assertEqual(row["pairing"]["quad4"], 11)
        self.assertEqual(row["cells"]["wedge"], 4)
        skin = meshio.read(self.out / "mixed/boundaries.vtu")
        self.assertEqual(int((skin.get_cell_data("BoundaryID", "quad") == 3).sum()), 11)
        tris = skin.get_cells_type("triangle")[skin.get_cell_data("BoundaryID", "triangle") == 3]
        self.assertEqual(len(tris), 2)
        self.assertTrue(all(set(edge) <= set(t) for t in tris))
        self._check_patch(self.out / "mixed/volume.vtu")

    def test_independent_lumen_volumes_and_tampered_archive(self):
        src = two_channels(self.root)
        row = quad_layers.export(src, self.cfg, self.out)
        self.assertEqual(row, quad_layers.verify(src, self.out))
        self.assertEqual(set(row["components"]), {"0", "1", "2"})
        for group in ("1", "2"):
            self.assertAlmostEqual(row["components"][group]["volume_m3"] * 1e9, 1.8)
        self.assertTrue(topology.audit_bundle(self.out / "mesh")["strict_pass"])
        fields = self.out / "mixed/columns.npz"
        with np.load(fields) as z:
            data = dict(z)
        data["quad_levels"][0, 0, 0] += 1
        np.savez_compressed(fields, **data)
        row["sha256"][fields.name] = _hash(fields)
        _write_json(self.out / "mixed/layers.json", row)
        with self.assertRaisesRegex(ValueError, "arrays differ"):
            quad_layers.verify(src, self.out)

    def test_subdivision_keeps_each_lumen_and_the_exact_fsi_trace(self):
        src = two_channels(self.root)
        cfg = load_json(EXAMPLES / "quad-branch.json")
        with self.assertRaisesRegex(ValueError, "wall spacing coverage"):
            quad_layers.export(src, cfg, self.out)
        self.assertFalse(self.out.exists())
        # At a right-angle crease the single crease direction bisects the normals.
        cfg["boundary_layer"]["wall_spacing"]["min_first_fraction"] = 0.7
        row = quad_layers.export(src, cfg, self.out)
        self.assertEqual(row, quad_layers.verify(src, self.out))
        for region in ("1", "2"):
            self.assertEqual(row["spacing"]["by_channel"][region]["face_coverage"], 1.0)
        self.assertEqual(set(row["components"]), {"0", "1", "2"})
        p, _, _, a, tags, _ = _load(src)
        wall = a.faces[tags == 3]
        skin = meshio.read(self.out / "mixed/boundaries.vtu")
        actual = skin.get_cells_type("triangle")[skin.get_cell_data("BoundaryID", "triangle") == 3]
        self.assertEqual(set(map(tuple, np.sort(actual))), set(map(tuple, np.sort(wall))))
        np.testing.assert_array_equal(p[wall], skin.points[wall])
        rep = row["subdivision"]
        self.assertEqual(rep["quads_per_front"], len(wall) * 3)
        self.assertEqual(row["cells"]["wedge"], len(wall))
        self.assertEqual(row["cells"]["hexahedron"], len(wall) * 6)
        self.assertGreaterEqual(rep["min_transition_ratio"], rep["centroid_min_ratio"] - 1e-13)
        self.assertGreater(rep["adjusted_apices"], 0)
        with np.load(self.out / "mixed/columns.npz") as z:
            self.assertEqual(z["reference_tet_ids"].shape, (5, len(wall), 3))
            for k, mids in enumerate(z["midpoints"]):
                ring = z["source_wedges"][k, :, 3:]
                mean = (skin.points[ring] + np.roll(skin.points[ring], -1, axis=1)) / 2
                np.testing.assert_array_equal(skin.points[mids], mean)
                self.assertEqual(len(np.unique(mids)), rep["split_edges_per_front"])
        self._check_patch(self.out / "mixed/volume.vtu")

    def test_subdivision_cfd_patch_areas_and_rejection(self):
        spec = load_json(EXAMPLES / "regrid-tube.json")
        for station in spec["geometry"]["stations"]:
            del station["thickness"]
        _write_json(self.root / "fluid.json", spec)
        bundle.build(self.root / "fluid.json", self.src)
        cfg = dict(
            front_style="subdivide",
            boundary_layer=dict(layers=2, thickness=0.00007),
            tet_companion=False,
        )
        for extra, reason in (
            (dict(min_subquad_quality=0.999), "front quality"),
            (dict(min_transition_ratio=0.99), "transition ratio"),
            (dict(max_cells=200), "budget"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                quad_layers.export(self.src, dict(cfg, **extra), self.out)
            self.assertFalse(self.out.exists())
        row = quad_layers.export(self.src, cfg, self.out)
        self.assertEqual(row, quad_layers.verify(self.src, self.out))
        self.assertNotIn("wedge", row["cells"])
        skin = meshio.read(self.out / "mixed/boundaries.vtu")
        p, _, _, a, tags, _ = _load(self.src)

        def area(coords, faces):
            f = coords[faces]
            v = np.cross(f[:, 1:-1] - f[:, :1], f[:, 2:] - f[:, :1])
            return np.linalg.norm(v, axis=2).sum() / 2

        for tag in np.unique(tags):
            actual = sum(
                area(skin.points, block.data[group == tag])
                for block, group in zip(skin.cells, skin.cell_data["BoundaryID"], strict=True)
            )
            self.assertAlmostEqual(actual / area(p, a.faces[tags == tag]), 1, places=11)
        self.assertEqual((skin.get_cell_data("BoundaryID", "quad") == 3).sum(), 72)
        self._check_patch(self.out / "mixed/volume.vtu")

    @unittest.skipUnless(find_spec("tetgen"), "requires TetGen")
    def test_branch_coverage_is_an_explicit_choice(self):
        bundle.build(EXAMPLES / "branch-fsi.json", self.src)
        with self.assertRaisesRegex(ValueError, "coverage"):
            quad_layers.export(self.src, self.cfg, self.out)
        row = quad_layers.export(self.src, load_json(EXAMPLES / "quad-branch.json"), self.out)
        rep = row["subdivision"]
        self.assertGreater(rep["min_transition_ratio"], rep["centroid_min_ratio"])
        self.assertLess(max(v["relative_error"] for v in row["components"].values()), 1e-10)
        footprint = meshio.read(self.out / "mixed/footprints.vtu")
        valid = footprint.cell_data["SpacingPass"][0]
        self.assertLess(valid.mean(), 1.0)
        self.assertGreaterEqual(valid.mean(), 0.95)
        self.assertAlmostEqual(valid.mean(), row["spacing"]["face_coverage"])
        self.assertAlmostEqual(
            footprint.cell_data["MaxColumnAngle_deg"][0].max(), row["spacing"]["max_angle_deg"]
        )
        skin = meshio.read(self.out / "mixed/boundaries.vtu")
        self.assertEqual(
            set(np.concatenate(skin.cell_data["BoundaryID"])), {1, 101, 102, 3, 11, 12, 14}
        )

    @unittest.skipUnless(find_spec("streamlit") and find_spec("plotly"), "requires GUI")
    def test_gui_pairs_subdivides_and_changes_layer_display(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(EXAMPLES.parent / "eonmesh/gui.py"), default_timeout=90).run()
        title = next(k for k, v in PRESETS.items() if v == "regrid-tube")
        app.sidebar.selectbox[0].select(title).run()
        app.sidebar.button[1].click().run()
        menu = "mesh-tool-regrid-tube"
        app.selectbox(key=menu).select(tools.ACTIONS["quad-surface"][0]).run()
        app.button(key="process-mesh").click().run()
        self.assertFalse(list(app.error) + list(app.exception))
        self.assertTrue(any(k.label == "四边形配对" for k in app.metric))
        app.selectbox(key=menu).select(tools.ACTIONS["quad-layers"][0]).run()
        app.checkbox(key="subdivide-front").check().run()
        app.button(key="process-mesh").click().run()
        self.assertFalse(list(app.error) + list(app.exception))
        self.assertTrue(any(k.label == "每层四边形" for k in app.metric))
        for field in (
            "距壁面层号",
            "流体连通区与固体",
            "壁面 · 间距验收",
            "壁面 · 最大法向夹角 (°)",
        ):
            next(box for box in app.selectbox if box.label == "结果着色").select(field).run()
            self.assertFalse(list(app.error) + list(app.exception))
            self.assertEqual(len(app.get("plotly_chart")), 2)
        if find_spec("tetgen"):
            app.checkbox(key="refill-front").check().run()
            app.button(key="process-mesh").click().run()
            self.assertFalse(list(app.error) + list(app.exception))
            self.assertTrue(any("完整层数覆盖率" in text.value for text in app.caption))
            for name in ("壁面 · 最少推进层数", "壁面 · 最多推进层数", "混合网格 · 四面体平均比"):
                field = next(box for box in app.selectbox if box.label == "结果着色")
                field.select(name).run()
                self.assertFalse(list(app.error) + list(app.exception))
                self.assertEqual(len(app.get("plotly_chart")), 2)
            next(box for box in app.number_input if "仅显示平均比" in box.label).set_value(
                0.0
            ).run()
            self.assertFalse(list(app.error) + list(app.exception))
            self.assertTrue(any("筛选出 0 个四面体" in text.value for text in app.caption))

    def test_quality_reverts_to_wedges_or_rejects_atomically(self):
        bundle.build(EXAMPLES / "regrid-tube.json", self.src)
        for override in (
            dict(min_transition_ratio=1.0),
            dict(preserve_wall=False),
            dict(max_cells=25),
        ):
            with self.assertRaises(ValueError):
                quad_layers.export(self.src, dict(self.cfg, **override), self.out)
            self.assertFalse(self.out.exists())
        cfg = dict(self.cfg, min_transition_ratio=1.0, pairing={}, tet_companion=False)
        row = quad_layers.export(self.src, cfg, self.out)
        self.assertEqual(row, quad_layers.verify(self.src, self.out))
        self.assertGreater(row["pairing"]["rejected_columns"], 0)
        self.assertEqual(row["cells"]["wedge"], 120)
        self.assertNotIn("hexahedron", row["cells"])

    def test_workbench_with_mixed_operator_audit(self):
        data = run((EXAMPLES / "regrid-tube.json").read_text())
        result = tools.process(
            data, "quad-layers", json.dumps(tools.defaults(data, "quad-layers")), True
        )
        self.assertEqual(result["reports"]["mixed-fe"]["unresolved_quadrature"], 0)
        with ZipFile(io.BytesIO(result["zip"])) as archive:
            self.assertIn("quad-layers/mixed/volume.vtu", archive.namelist())
            self.assertIn("quad-layers/mesh/interface.csv", archive.namelist())
            self.assertIn("mixed-fe/operators.npz", archive.namelist())
