import io
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import image_fairing, image_tet, material_fill
from eonmesh.image_gui import _inputs
from eonmesh.image_samples import dissection, tube
from eonmesh.partition import _load
from eonmesh.quality import analyze
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DEPS = find_spec("igl") and find_spec("scipy")


def _image(labels):
    return dict(labels_zyx=labels, spacing_mm=[1, 1, 1], origin_mm=[0, 0, 0], direction=np.eye(3))


def _reject_first_two_pass_counts():
    fill = material_fill._fill

    def try_fill(*args):
        if args[-3]["passes"] > 1:
            raise ValueError("missing face")
        return fill(*args)

    return patch.object(material_fill, "_fill", side_effect=try_fill)


class ImageInputs(unittest.TestCase):
    def test_preview_header_and_object_arrays(self):
        for spacing in (
            np.array([1, 2, 3]),
            np.array([1, 2, 3], dtype=object),
            np.array([0, 2, 3]),
        ):
            blob = io.BytesIO()
            np.savez_compressed(blob, **dict(tube(), spacing_mm=spacing))
            if spacing.dtype.kind == "O" or np.min(spacing) == 0:
                with self.assertRaises(ValueError):
                    _inputs(blob.getvalue())
            else:
                image, step = _inputs(blob.getvalue())
                np.testing.assert_array_equal(image, tube()["labels_zyx"])
                np.testing.assert_array_equal(step, spacing)

    def test_configuration(self):
        for bad in (
            dict(max_shift_vox=0.5),
            dict(iterations=True),
            dict(lock_planes=["x+", "x+"]),
            dict(flow=dict(fluid=[1, 2], solid=[2], inlet="x+", outlets={"x-": 2})),
            dict(flow=dict(fluid=[1], solid=[], inlet="x+", outlets={"x+": 2})),
            dict(flow=dict(fluid=[1], solid=[], inlet="x+", outlets={"x-": 3})),
            dict(flow=dict(fluid=[1], solid=[], inlet="x+", outlets={"x-": 2}, anatomy=True)),
            dict(simplify=dict(passes=13)),
            dict(refine=dict(labels=[1, 0])),
        ):
            with self.assertRaises(ValueError):
                image_tet.settings(bad)

    def test_global_bound_covers_gap_and_nontrivial_permutation(self):
        grid = np.array([[1, 1, 1], [0, 0, 0], [1, 1, 0], [3, 1, 1], [1, 0, 0]])
        u = np.array(
            [[0.0, 0.0, 0.15], [0.0, 0.1, 0], [0.0, 0.22, 0], [0.3, 0.1, 0], [0.0, 0, 0.05]]
        )
        result = image_fairing.bound(u, image_fairing._differences(grid))
        complete = np.zeros((6, 4, 4, 3))
        complete[tuple((grid + 1).T)] = u
        expected = np.linalg.norm(
            [np.linalg.norm(np.diff(complete, axis=k), axis=-1).max() for k in range(3)]
        )
        self.assertAlmostEqual(result, expected)


@unittest.skipUnless(DEPS, "requires SciPy and libigl")
class ImageJobs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.src = self.path / "source.npz"
        self.out = self.path / "result"

    def test_rotated_tube_fairing_refinement_and_archive(self):
        data = tube()
        np.savez(self.src, **data)
        row = image_tet.export(self.src, load_json(EXAMPLES / "image-fsi.json"), self.out)
        self.assertEqual(row, image_tet.verify(self.src, self.out))
        self.assertLess(row["max_component_volume_error"], 1e-10)
        self.assertGreater(row["tet4"], 6 * row["image"]["hex8"])
        self.assertLessEqual(row["max_shift_vox"], 0.42)
        self.assertLess(row["fairing"]["displacement_lipschitz_bound"], 1)
        self.assertGreaterEqual(row["min_swept_jacobian"], 0.35)
        self.assertGreater(row["fairing"]["steps"], 0)
        self.assertTrue((np.diff(row["fairing"]["area_mm2"]) < 0).all())
        x, t, r, a, tags, _ = _load(self.out / "mesh")
        self.assertEqual(set(tags), {1, 2, 3, 11, 12, 14})
        self.assertEqual((a.neighbors >= 0).sum(), row["interface_faces"])
        with np.load(self.out / "materials" / "mapping.npz") as z:
            fixed = np.flatnonzero(z["locked"])
            np.testing.assert_array_equal(z["points"][fixed], x[fixed])
            np.testing.assert_array_equal(
                z["voxel_labels"][z["source_cell"] // 6], np.where(r == 10, 7, 8)
            )
        grid = ((1000 * x - data["origin_mm"]) @ data["direction"]) / data["spacing_mm"]
        for tag, expected in ((1, -0.5), (2, 9.5), (11, -0.5), (12, 9.5)):
            np.testing.assert_allclose(grid[a.faces[tags == tag], 0], expected, atol=1e-12)
        artifact = self.out / "materials" / "image.json"
        artifact.write_text(artifact.read_text().replace('"components": 2', '"components": 5'))
        with self.assertRaises(ValueError):
            image_tet.verify(self.src, self.out)

    def test_ids_missing_ports_and_rejection_are_atomic(self):
        item = tube()
        np.savez(self.src, **item)
        cfg = load_json(EXAMPLES / "image-fsi.json")
        cfg["iterations"] = 0
        cfg.pop("refine")
        for change in (
            {"max_cells": 5},
            {"refine": {"labels": [100]}},
            {"flow": dict(cfg["flow"], solid=[9])},
            {"flow": dict(cfg["flow"], inlet="y-")},
        ):
            with self.assertRaises(ValueError):
                image_tet.export(self.src, {**cfg, **change}, self.out)
            self.assertFalse(self.out.exists())
        lab = np.array([[[1, 0], [0, 1]]])
        with self.assertRaisesRegex(ValueError, "non-manifold"):
            image_tet.generate(**_image(lab), options={})

    def test_dissection_keeps_two_distinct_tear_components(self):
        data = dissection()
        np.savez(self.src, **data)
        cfg = load_json(EXAMPLES / "image-dissection.json")
        row = image_tet.export(self.src, cfg, self.out)
        self.assertEqual(row, image_tet.verify(self.src, self.out))
        self.assertTrue(row["anatomy"]["strict_pass"])
        self.assertEqual(len(row["anatomy"]["tears"]), 2)
        self.assertEqual(row["components"], 6)
        *_, anatomy = _load(self.out / "mesh")
        self.assertEqual(set(anatomy), {1, 2, 3, 4, 5})
        data["labels_zyx"][2:5, 5, 2:4] = 1
        with self.assertRaisesRegex(ValueError, "invalid image anatomy"):
            image_tet.generate(**data, options=cfg)

    @unittest.skipUnless(find_spec("tetgen"), "requires TetGen")
    def test_coarse_fill_retains_shared_skin_without_bogus_ancestry(self):
        np.savez(self.src, **tube())
        opts = load_json(EXAMPLES / "image-free.json")
        row = image_tet.export(self.src, opts, self.out)
        self.assertEqual(row, image_tet.verify(self.src, self.out))
        coarse = row["simplification"]
        self.assertGreater(coarse["removed_surface_nodes"], 0)
        self.assertGreaterEqual(coarse["reduction"], 0.25)
        with np.load(self.out / "materials" / "mapping.npz") as z:
            self.assertNotIn("source_cell", z.files)
            self.assertEqual(len(z["refill_parent"]), row["tet4"])
            self.assertTrue(set(np.flatnonzero(z["locked"])).issubset(z["retained_surface_nodes"]))

    @unittest.skipUnless(find_spec("tetgen"), "requires TetGen")
    def test_nested_void_and_island_remain_distinct(self):
        lab = np.full((7, 7, 7), 3, int)
        lab[1:-1, 1:-1, 1:-1] = 0
        lab[2:5, 2:5, 2:5] = 3
        cfg = dict(iterations=0, simplify=dict(passes=2), refine=dict(labels=[3], method="longest"))
        d, flow = image_tet.generate(**_image(lab), options=cfg)
        self.assertIsNone(flow)
        self.assertEqual(d[-1]["components"], 2)
        self.assertGreater(d[-1]["simplification"]["void_cells_removed"], 0)
        np.testing.assert_allclose(d[1]["mapping.npz"]["output_components_mm3"], [218, 27])
        self.assertGreater(d[-1]["tet4"], d[-1]["simplification"]["tet4"])

    @unittest.skipUnless(find_spec("tetgen"), "requires TetGen")
    def test_backoff_stops_at_first_valid_fill(self):
        # Splitting a single tetrahedron's base at its centroid gives exactly
        # one removable node and a unique fill once the base is restored.
        p = np.vstack((np.zeros(3), np.eye(3), [1 / 3, 1 / 3, 0]))
        t = np.array([[0, 1, 4, 3], [1, 2, 4, 3], [2, 0, 4, 3]])
        a = analyze(p, t, np.full(3, 7))
        labels = np.array([7])
        tags = np.where((a.faces == 4).any(axis=1), 7, 22)
        inputs = (p, t, a, np.zeros(3, int), labels, tags, np.zeros(5, bool))
        with _reject_first_two_pass_counts() as calls:
            mesh, _, kept, info = material_fill.simplify(*inputs, dict(passes=3), 20, 0.05)
        self.assertEqual([c.args[-3]["passes"] for c in calls.call_args_list], [3, 2, 1])
        self.assertEqual([v["passes"] for v in info["rejected_passes"]], [3, 2])
        self.assertEqual(info["settings"]["passes"], 1)
        self.assertEqual(info["removed_surface_nodes"], 1)
        self.assertAlmostEqual(info["reduction"], 2 / 3)
        np.testing.assert_array_equal(kept, np.arange(4))
        np.testing.assert_array_equal(np.sort(mesh[4]), [7, 22, 22, 22])
        with self.assertRaisesRegex(ValueError, "insufficient reduction"):
            material_fill.simplify(*inputs, dict(passes=1, min_reduction=0.8), 20, 0.05)

    @unittest.skipUnless(find_spec("tetgen"), "requires TetGen")
    def test_backoff_only_commits_recovered_faces(self):
        with _reject_first_two_pass_counts() as calls:
            d, _ = image_tet.generate(**tube(), options=dict(iterations=0, simplify=dict(passes=3)))
        # TetGen may also reject the one-pass surface of this oblique tube.
        # Check each retry and the actual recovered faces instead of assuming
        # the same triangulation on every platform.
        info = d[-1]["simplification"]
        accepted = info["settings"]["passes"]
        self.assertIn(accepted, (0, 1))
        self.assertEqual(
            [c.args[-3]["passes"] for c in calls.call_args_list], list(range(3, accepted - 1, -1))
        )
        rejected = info["rejected_passes"]
        self.assertEqual([v["passes"] for v in rejected], list(range(3, accepted, -1)))
        self.assertEqual([v["reason"] for v in rejected[:2]], ["missing face"] * 2)
        self.assertTrue(all(v["reason"] for v in rejected))
        p, faces, pairs, tags, labels, fixed, options, _, _ = calls.call_args.args
        required, owners, _, _ = material_fill.decimate(p, faces, pairs, tags, fixed, options)
        skin = d[0]["boundaries.vtu"]
        ids = skin.point_data["VolumePointID"][skin.cells[0].data]
        mapping = d[1]["mapping.npz"]
        original = mapping["retained_surface_nodes"][ids]
        np.testing.assert_allclose(mapping["output_components_mm3"], mapping["components_mm3"])

        def oriented_rows(f, a, b):
            offsets = (f.argmin(axis=1)[:, None] + np.arange(3)) % 3
            tri = np.take_along_axis(f, offsets, axis=1)
            return sorted(map(tuple, np.column_stack((tri, a, b))))

        other = np.where(owners[:, 1] < 0, 0, labels[owners[:, 1]])
        self.assertEqual(
            oriented_rows(
                original, skin.cell_data["OwnerRegion"][0], skin.cell_data["OtherRegion"][0]
            ),
            oriented_rows(required, labels[owners[:, 0]], other),
        )

    def test_reversed_material_face_is_rejected(self):
        pairs = np.array([[0, -1], [0, -1], [0, -1], [0, -1]])
        tri = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
        tri[0] = tri[0, ::-1]
        with self.assertRaises(ValueError):
            material_fill.classify(np.array([[0, 1, 2, 3]]), tri, pairs)

    @unittest.skipUnless(find_spec("streamlit") and find_spec("plotly"), "requires GUI")
    def test_slice_preview_and_two_views(self):
        from streamlit.testing.v1 import AppTest

        gui = EXAMPLES.parent / "eonmesh" / "gui.py"
        app = AppTest.from_file(str(gui), default_timeout=90).run()
        app.toggle(key="image-mode").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        app.selectbox(key="image-select").select("五标签夹层 · 两处破口").run()
        app.button(key="image-submit").click().run()
        self.assertFalse(list(app.error) + list(app.exception))
        self.assertEqual(len(app.get("plotly_chart")), 2)
        self.assertEqual(app.metric[0].value, "7,000")
        app.sidebar.text_area[0].set_value("{}").run()
        self.assertEqual(len(app.get("plotly_chart")), 1)
