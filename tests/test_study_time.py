"""A temporal check must see phase and local errors even when means match."""

import math
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import fsi_study, study_time
from eonmesh.bundle import _hash, _write_json
from eonmesh.schema import load_json
from eonmesh.time_difference import _on_grid, _rms, difference

EXAMPLE = Path(__file__).parents[1] / "examples" / "fsi-study.json"
ZERO = dict(absolute=0.0, relative=0.0)


def cycle(pressure):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 3, 0]], float)
    triangles = np.array([[0, 1, 2], [2, 1, 3]])
    n = len(pressure)
    rows = [dict(pressure_drop_Pa=p) for p in pressure]
    fields = dict(OSI_defined=np.ones(2, bool), OSI=np.array([0.1, 0.4]), TAWSS_Pa=np.ones(2))
    values = dict(OSI=0.3, TAWSS_Pa=1.0, pressure_drop_Pa=0.0, wall_displacement_m=1.0)
    return fsi_study.SampledPeriod(
        points,
        triangles,
        np.array([0.5, 1.0]),
        np.zeros((n, 2, 3)),
        np.zeros((n, 4, 3)),
        rows,
        fields,
        dict(qoi=values),
    )


class TimeComparison(unittest.TestCase):
    def test_nested_grid_retains_intermediate_reversals(self):
        a, b = cycle([0.0, 0.0, 0.0]), cycle([0.0, 1.0, 0.0, -1.0, 0.0])
        data = difference(a, b, dict(pressure_drop_Pa=ZERO))["quantities"]["pressure_drop_Pa"]
        self.assertTrue(data["observation"]["passed"])
        self.assertFalse(data["passed"])
        self.assertAlmostEqual(data["waveform_rms"]["error"], math.sqrt(1 / 3))
        self.assertAlmostEqual(_rms(np.array([-1.0, 1.0])), math.sqrt(1 / 3))
        np.testing.assert_array_equal(
            _on_grid(np.array([1.0, 2.0, 3.0]), 4), [1.0, 1.5, 2.0, 2.5, 3.0]
        )
        with self.assertRaisesRegex(ValueError, "nested"):
            difference(a, cycle([0.0, 0.0, 0.0, 0.0]), dict(pressure_drop_Pa=ZERO))

    def test_exact_space_and_time_mass_for_linear_displacement(self):
        # v(t,x) = t * phi_0 on the first triangle, vanishes on the second.
        # mean(t^2) = 1/3, mean(phi_0^2) = 1/6, area fraction = 1/3.
        a = cycle([0.0, 0.0, 0.0])
        b = deepcopy(a)
        b.displacement[:, 0, 1] = [0.0, 0.5, 1.0]
        d = difference(a, b, dict(wall_displacement_m=ZERO))
        item = d["quantities"]["wall_displacement_m"]
        self.assertAlmostEqual(item["waveform_rms"]["error"], math.sqrt(1 / 54))
        self.assertFalse(d["passed"])
        b.points[0, 1] = 1e-13
        with self.assertRaisesRegex(ValueError, "identical reference"):
            difference(a, b, dict(wall_displacement_m=ZERO))

    def test_osi_support_and_wall_shear_sign(self):
        a = cycle([0.0, 0.0, 0.0])
        b = deepcopy(a)
        a.shear[:, :, 0] = 1.0
        b.shear[:, :, 0] = -1.0
        b.fields["OSI"] = np.array([0.3, 0.3])
        data = difference(a, b, dict(TAWSS_Pa=ZERO, OSI=ZERO))["quantities"]
        self.assertTrue(data["TAWSS_Pa"]["wall_rms"]["passed"])
        self.assertEqual(data["TAWSS_Pa"]["waveform_rms"]["error"], 2.0)
        self.assertAlmostEqual(data["OSI"]["wall_rms"]["error"], math.sqrt(0.02))
        b.fields["OSI_defined"][0] = False
        b.fields["OSI"][0] = np.nan
        data = difference(a, b, dict(OSI=dict(absolute=1.0, relative=0.0)))["quantities"]["OSI"]
        self.assertFalse(data["passed"])
        self.assertAlmostEqual(data["validity"]["shared_area_fraction"], 2 / 3)
        a.fields["OSI_defined"][1] = False
        data = difference(a, b, dict(OSI=ZERO))["quantities"]["OSI"]
        self.assertNotIn("wall_rms", data)
        self.assertFalse(data["passed"])

    def test_controls_and_nonintegral_previous_horizon(self):
        spec = load_json(EXAMPLE)
        plan = fsi_study._plan(spec)
        cfg = dict(direction="tangential", level=1, periods=4)
        self.assertEqual(study_time._settings(cfg, spec, plan)["steps_per_period"], [8, 16, 32])
        for edit in [
            dict(direction="invalid"),
            dict(level=0),
            dict(level=True),
            dict(level=4),
            dict(periods=2),
            dict(periods=3.0),
            *(dict(steps_per_period=g) for g in [[8], [8, 12], [4, 8], [8, 16, 8], [8, True]]),
        ]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                study_time._settings({**cfg, **edit}, spec, plan)
        spec["case"]["fsi"]["steps"] = 17
        with self.assertRaisesRegex(ValueError, "complete period"):
            study_time._settings(cfg, spec, plan)

    @unittest.skipUnless(os.environ.get("EONMESH_STUDY_SOLVER"), "requires EONSim")
    def test_solver_periods_replay_and_tampering(self):
        spec = load_json(EXAMPLE)
        spec["families"] = {"core": [2, 3, 4]}
        solver = os.environ["EONMESH_STUDY_SOLVER"]
        cfg = dict(direction="core", level=1, periods=3, steps_per_period=[8, 16])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, out = root / "study", root / "time"
            _write_json(root / "plan.json", spec)
            fsi_study.run(root / "plan.json", source, solver)
            with self.assertRaisesRegex(ValueError, "original EONSim"):
                study_time.run(source, out, EXAMPLE, cfg)
            self.assertFalse(out.exists())
            report = study_time.run(source, out, solver, cfg)
            self.assertTrue(report["source_reproduced"])
            self.assertEqual([r["period"] for r in report["grids"][0]["periods"]], [2, 3])
            self.assertEqual(len(report["grids"][1]["last_series"]), 17)
            with patch.object(fsi_study, "_solve", side_effect=AssertionError("solver rerun")):
                self.assertEqual(study_time.verify(source, out), report)
            html = out / "index.html"
            page = html.read_bytes()
            self.assertIn(b"<svg", page)
            self.assertNotIn(b"<script", page)
            html.write_bytes(page + b" ")
            with self.assertRaisesRegex(ValueError, "differs"):
                study_time.verify(source, out)
            html.write_bytes(page)
            path = out / "steps-8" / "result_step2.vtu"
            original = path.read_bytes()
            self.assertEqual([s["step"] for s in report["grids"][0]["startup"]], list(range(1, 9)))
            path.write_bytes(path.with_name("result_step3.vtu").read_bytes())
            with self.assertRaisesRegex(ValueError, "interface traces"):
                study_time.verify(source, out)
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "differs"):
                study_time.verify(source, out)
            path.write_bytes(original)
            # Replace both sides consistently and update their digests. The prior
            # complete period must still be recomputed from the actual snapshots.
            files = load_json(out / "files.json")
            for suffix in ("", "_solid"):
                path = out / "steps-8" / f"result_step10{suffix}.vtu"
                path.write_bytes(path.with_name(f"result_step11{suffix}.vtu").read_bytes())
                files["steps-8"][path.name] = _hash(path)
            _write_json(out / "files.json", files)
            with self.assertRaisesRegex(ValueError, "differs"):
                study_time.verify(source, out)
