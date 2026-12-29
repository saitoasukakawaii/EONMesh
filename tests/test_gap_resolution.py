"""Exact gap coverage, physical patch contacts and targeted complete-star cuts."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import meshio
import numpy as np

from eonmesh import cli, gap_refinement, gap_resolution, subdivide_bundle
from eonmesh.bundle import _hash, _write_json, build
from eonmesh.partition import _load
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from tests.test_dual_lumen import two_channels

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def box(start, end, port=False):
    p = np.array([[i % 2, i // 2 % 2, i // 4] for i in range(8)], float)
    t = np.array(
        [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]
    )
    a = analyze(p, t, np.full(len(t), 10))
    boundary = {tuple(sorted(f)): 1 if port and max(p[f, 0]) == 0 else 3 for f in a.faces}
    cfg = gap_resolution.settings(dict(segments_m=[[start, end]], min_spans=2))
    return next(gap_resolution._survey(p, t, np.ones(len(t), int), boundary, cfg))[3][0]


class ChordTests(unittest.TestCase):
    def test_shared_edges_are_counted_once(self):
        chord = box([-1, -1, -1], [2, 2, 2])
        self.assertEqual(len(chord), 1)
        self.assertEqual(chord[0][2], list(range(6)))
        self.assertEqual(chord[0][0] * 3, 1)
        self.assertEqual(chord[0][1] * 3, 2)
        chord = box([0.25, 0.75, -1], [0.25, 0.75, 2])
        self.assertEqual(len(chord), 3)
        self.assertEqual([12 * (v - u) for u, v, *_ in chord], [1, 2, 1])
        near = box(
            [0.25, float(np.nextafter(0.25, 1.0)), -1], [0.25, float(np.nextafter(0.25, 1.0)), 2]
        )
        self.assertEqual(len(near), 3)
        self.assertGreater(near[1][1] - near[1][0], 0)
        self.assertEqual(len(box([0.25, 0.25, -1], [0.25, 0.25, 2])), 2)

    def test_ambiguous_and_incomplete_intersections_fail(self):
        for start, end, reason in [
            ([0, 0, 0], [1, 0, 0], "follows"),
            ([0.5, 0.5, 0.5], [2, 2, 2], "incomplete"),
            ([0.5, 0.5, 1.1], [2, 2, 2], "expected 1"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                box(start, end)
        with self.assertRaisesRegex(ValueError, "port"):
            box([-1, 0.25, 0.4], [2, 0.25, 0.4], True)

    def test_invalid_controls(self):
        ok = dict(segments_m=[[[0, 0, 0], [0, 0, 1]]], min_spans=3)
        for edit in [
            dict(min_spans=True),
            dict(expected_chords=0),
            dict(max_pairs=-1),
            dict(max_span_fraction=0.0),
            dict(max_span_fraction=1.1),
            dict(segments_m=[[1, 2, 3]]),
            dict(segments_m=[[[0, 0, 0]] * 2]),
            dict(segments_m=[[[0, 0, 0], [1, 0, float("nan")]]]),
        ]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                gap_resolution.settings({**ok, **edit})
        with self.assertRaises(ValueError):
            gap_refinement.settings(dict(method="gap", measurement=ok, min_mean_ratio=2))


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = two_channels(self.root)
        self.measure = dict(
            segments_m=[
                [[x / 1e6, 0, z / 1e6], [x / 1e6, 0.0035, z / 1e6]]
                for x, z in [(417, 620), (806, 1000), (1410, 1210)]
            ],
            expected_chords=2,
            min_spans=6,
            max_span_fraction=0.32,
        )
        self.options = dict(method="gap", measurement=self.measure, min_mean_ratio=0.04)

    def test_dual_measurement_and_rehashed_fields(self):
        out = self.root / "audit"
        data = gap_resolution.export(self.source, self.measure, out)
        self.assertEqual(data, gap_resolution.verify(self.source, out))
        self.assertEqual(data["failed_chords"], 2)
        self.assertEqual([x["channel"] for x in data["chords"]], [1, 2] * 3)
        np.testing.assert_allclose([x["length_m"] for x in data["chords"]], 0.001)
        with np.load(out / "indicators.npz") as z:
            values = z["error"]
        self.assertEqual(np.count_nonzero(values), data["marked_cells"])
        self.assertFalse(values[_load(self.source)[2] == 20].any())
        path = out / "indicators.npz"
        np.savez(path, error=values + 1)
        data["sha256"][path.name] = _hash(path)
        _write_json(out / "gaps.json", data)
        with self.assertRaisesRegex(ValueError, "arrays differ"):
            gap_resolution.verify(self.source, out)

    def test_targeted_refinement_preserves_exact_surfaces_and_channel_fields(self):
        out = self.root / "fine"
        p, t, r, a, tags, _ = _load(self.source)
        data = self.root / "inputs.npz"
        np.savez(data, nodal=2 * p + 1.0, cell_density=1 + (np.arange(len(t)) % 5))
        info = subdivide_bundle.export(self.source, self.options, out, data)
        self.assertEqual(info, subdivide_bundle.verify(self.source, out, data))
        self.assertLess(info["target_cells"], len(t) + 40)
        self.assertGreater(info["target_cells"], len(t))
        self.assertEqual(info["surveys"][0]["failed_chords"], 2)
        self.assertEqual(info["surveys"][-1]["failed_chords"], 0)
        x, c, s, b, tag, _ = _load(out / "mesh")
        np.testing.assert_array_equal(x[: len(p)], p)
        np.testing.assert_array_equal(c[s == 20], t[r == 20])

        def trace(faces, labels):
            return sorted((tuple(sorted(f)), k) for f, k in zip(faces, labels))

        self.assertEqual(trace(a.faces, tags), trace(b.faces, tag))
        for key in ("nodal", "cell_density"):
            errors = info[key + "_component_error"]
            self.assertEqual(set(errors), {"1", "2", "20"})
            self.assertLess(max(errors.values()), 1e-12)
        with np.load(out / "lineage.npz") as h:
            np.testing.assert_allclose(h["nodal"], 2 * x + 1.0, rtol=0, atol=1e-15)
        hold = subdivide_bundle.export(out / "mesh", self.options, self.root / "hold")
        self.assertEqual(hold["stages"], [])
        self.assertTrue(
            gap_resolution.export(out / "mesh", self.measure, self.root / "after")["passed"]
        )

    def test_partial_chord_budget_and_failed_refinement_do_not_publish(self):
        for edit, reason in [
            (dict(expected_chords=1), "expected 1"),
            (dict(max_pairs=1), "budget"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                gap_resolution.export(self.source, {**self.measure, **edit}, self.root / "bad")
        with self.assertRaisesRegex(ValueError, "no admissible"):
            subdivide_bundle.export(
                self.source, dict(**self.options, max_cells=504), self.root / "bad"
            )
        self.assertFalse((self.root / "bad").exists())

    def test_refuse_quality_violation_and_incomplete_budget(self):
        before = _hash(self.source / "manifest.json")
        for edit, reason in [
            (dict(min_mean_ratio=0.6), "no admissible"),
            (dict(min_mean_ratio=0.8), "source violates"),
            (dict(max_batches=1, measurement={**self.measure, "min_spans": 10}), "max_batches"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                subdivide_bundle.export(self.source, {**self.options, **edit}, self.root / "failed")
            self.assertFalse((self.root / "failed").exists())
        self.assertEqual(_hash(self.source / "manifest.json"), before)

    def test_cli_and_immutable_replay(self):
        recipe = self.root / "target.json"
        _write_json(recipe, self.options)
        out = self.root / "audit"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                cli.main(["gap-audit", str(self.source), str(recipe), "-o", str(out), "--strict"]),
                1,
            )
            self.assertEqual(cli.main(["gap-audit-check", str(self.source), str(out)]), 0)
            self.assertEqual(
                cli.main(["gap-audit-check", str(self.source), str(out), "--strict"]), 1
            )
        with self.assertRaisesRegex(ValueError, "separate error"):
            subdivide_bundle.export(
                self.source, self.options, self.root / "no", out / "indicators.npz"
            )
        with self.assertRaises(FileExistsError):
            gap_resolution.export(self.source, self.measure, out)
        self.assertEqual(gap_resolution.verify(self.source, out)["failed_chords"], 2)

    @unittest.skipUnless(find_spec("igl") and find_spec("tetgen"), "requires surface extras")
    def test_original_throat_positions_measured_and_replayed(self):
        src = self.root / "neck"
        out = self.root / "neck-fine"
        build(EXAMPLES / "narrow-channel.json", src)
        cfg = load_json(EXAMPLES / "narrow-refine.json")
        result = subdivide_bundle.export(src, cfg, out)
        self.assertEqual(result, subdivide_bundle.verify(src, out))
        self.assertGreaterEqual(result["min_quality"], cfg["min_mean_ratio"])
        audit = self.root / "report"
        final = gap_resolution.export(out / "mesh", cfg["measurement"], audit)
        self.assertTrue(final["passed"])
        self.assertEqual(len(final["chords"]), 17)
        view = meshio.read(audit / "spans.vtu")
        self.assertEqual(len(view.cells[0].data), final["spans"])
        self.assertEqual(final, gap_resolution.verify(out / "mesh", audit))
        (audit / "index.html").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs"):
            gap_resolution.verify(out / "mesh", audit)


@unittest.skipUnless(
    all(find_spec(k) for k in ("streamlit", "plotly", "tetgen", "igl")),
    "requires workbench and surface extras",
)
class WorkbenchTests(unittest.TestCase):
    def test_measurement_before_and_after_with_both_color_fields(self):
        from streamlit.testing.v1 import AppTest

        from eonmesh import workbench_tools as tools
        from eonmesh.viewer import PRESETS

        app = AppTest.from_file(
            str(EXAMPLES.parent / "eonmesh" / "gui.py"), default_timeout=150
        ).run()
        sample = next(k for k, v in PRESETS.items() if v == "narrow-channel")
        app.sidebar.selectbox[0].select(sample).run()
        app.sidebar.button[1].click().run()
        app.selectbox(key="mesh-tool-narrow-channel").select(tools.ACTIONS["gap-audit"][0]).run()
        app.checkbox(key="gap-chain").check().run()
        app.button(key="process-mesh").click().run()
        self.assertFalse(list(app.error) + list(app.exception))
        self.assertEqual(len(app.get("plotly_chart")), 2)
        after = next(c for c in app.metric if c.label == "未达标壁间段")
        self.assertEqual(after.value, "0")
        result = app.session_state["processed"][1]
        with ZipFile(io.BytesIO(result["zip"])) as z:
            self.assertTrue(
                {
                    "gap-audit/index.html",
                    "gap-after/index.html",
                    "subdivide-tet/mesh/volume.vtu",
                }.issubset(z.namelist())
            )
        next(r for r in app.radio if r.label == "测线结果").set_value("细化前").run()
        before = next(c for c in app.metric if c.label == "未达标壁间段")
        self.assertEqual(int(before.value), result["reports"]["gap-audit"]["failed_chords"])
        next(b for b in app.selectbox if b.label == "结果着色").select(
            tools.FIELDS["Channel"]
        ).run()
        self.assertFalse(list(app.error) + list(app.exception))
        self.assertEqual(len(app.get("plotly_chart")), 2)
