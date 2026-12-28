"""Directional controls and a manufactured P1 wall gradient on a moving tube."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh.domains import label_faces, split
from eonmesh.fsi_study import _fluid, _plan, run, verify
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.tube import generate

EXAMPLE = Path(__file__).parents[1] / "examples" / "fsi-study.json"


class StudyTests(unittest.TestCase):
    def test_independent_layers_and_unchanged_geometry(self):
        plan = _plan(load_json(EXAMPLE))
        self.assertEqual(len({v[0]["run"] for v in plan.values()}), 1)
        for name, rows in plan.items():
            previous = 0
            for level in rows:
                p, c, r, _ = generate(level["recipe"]["geometry"], 0.001)
                self.assertGreater(len(c), previous)
                previous = len(c)
                data = analyze(p, c, r)
                wall = p[np.unique(data.faces[data.neighbors >= 0])]
                np.testing.assert_allclose(np.linalg.norm(wall[:, 1:], axis=1), 0.01)
                self.assertTrue(np.isclose(np.linalg.norm(p[:, 1:], axis=1), 0.007).any())
                for key, v in level["spacing_mm"].items():
                    if key != name:
                        self.assertEqual(v, rows[0]["spacing_mm"][key])

    def test_invalid_case_and_spacing(self):
        for key, vals in (("tangential", [10, 9, 8]), ("core", [1, 2, 1]), ("normal", [1, 1.5, 2])):
            s = load_json(EXAMPLE)
            s["families"][key] = vals
            with self.assertRaises(ValueError):
                _plan(s)
        s = load_json(EXAMPLE)
        s["period_s"] = 0.037
        with self.assertRaisesRegex(ValueError, "period"):
            _plan(s)

    def test_exact_shear_pressure_and_flow(self):
        g = load_json(EXAMPLE)["mesh"]["geometry"]
        p, c, r, b = generate(g, 0.001)
        a = analyze(p, c, r)
        domain, _ = split(p, c, r, a, label_faces(a, b))
        x = domain.points
        velocity = np.zeros_like(x)
        velocity[:, 0] = 1 + 2 * x[:, 1]
        pressure = 8.0 - 100.0 * x[:, 0]
        fluid = analyze(x, domain.cells, np.full(len(domain.cells), 10))
        owners = {tuple(sorted(row)): i for row, i in zip(fluid.faces, fluid.owners)}
        wall = domain.faces[domain.tags == 3]
        index = np.array([owners[tuple(sorted(row))] for row in wall])
        values, tau = _fluid(domain, x, velocity, pressure, 0.5, index)
        self.assertAlmostEqual(values["pressure_drop_Pa"], 4.0)
        self.assertAlmostEqual(values["outlet_2_m3_s"], 2 * np.sqrt(2) * 0.01**2)
        a, b, c = x[wall.T]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        np.testing.assert_allclose(np.linalg.norm(tau, axis=1), np.abs(n[:, 1]))
        # Rigid rotation of both velocity and mesh leaves co-moving traces unchanged.
        rotation = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        _, rotated = _fluid(domain, x @ rotation, velocity @ rotation, pressure, 0.5, index)
        np.testing.assert_allclose(rotated, tau, atol=1.0e-13)

    @unittest.skipUnless(os.environ.get("EONMESH_STUDY_SOLVER"), "requires real EONSim solver")
    def test_actual_cycle_and_failed_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "study"
            result = run(EXAMPLE, out, os.environ["EONMESH_STUDY_SOLVER"])
            self.assertEqual(result, verify(out))
            receipt = load_json(out / "runs.json")
            self.assertEqual(len(receipt["runs"]), 7)
            name = next(iter(receipt["runs"]))
            path = out / name / "result_step10.vtu"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify(out)
