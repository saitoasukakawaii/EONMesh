"""Existing CFD and FSI core deformation, no dependency on a tetrahedralizer."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh.bundle import build, check
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.layer_insertion import export, settings
from eonmesh.partition import _load
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class InsertionTests(unittest.TestCase):
    def test_controls(self):
        for spec in (
            {"method": "?"},
            {"balance_above_deg": 95},
            {"min_jacobian": 0},
            {"min_core_quality": True},
            {"max_cells": 1.5},
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                settings(dict(layers=2, thickness=0.1), spec)
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            settings(dict(layers=2, thickness=0.1, adaptive_front={}), {})

    @unittest.skipUnless(find_spec("igl") and find_spec("scipy"), "requires libigl and SciPy")
    def test_fsi_existing_volume_and_map(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("eonmesh.surface._tetgen", side_effect=AssertionError),
        ):
            root = Path(tmp)
            src, dest = root / "src", root / "dest"
            build(EXAMPLES / "regrid-tube.json", src)
            p, t, r, a, tags, _ = _load(src)
            cfg = load_json(EXAMPLES / "insert-layers.json")
            report = export(src, cfg, dest)
            self.assertAlmostEqual(report["min_jacobian"], 0.81)
            self.assertEqual(len(report["trials"]), 3)
            q, c, m, b, labels, _ = _load(dest)
            self.assertEqual(len(c) - len(t), report["fluid_wedges"] * 3)
            np.testing.assert_array_equal(t[r == 20], c[: len(t)][r == 20])
            np.testing.assert_array_equal(p[t[r == 20]], q[t[r == 20]])
            ids = np.unique(a.faces[tags == 3])
            transform = np.arange(len(p))
            transform[ids] = np.arange(len(ids)) + report["core_offset"]
            np.testing.assert_array_equal(transform[t[r == 10]], c[: len(t)][r == 10])
            self.assertEqual(
                set(map(tuple, np.sort(a.faces[tags == 3], axis=1))),
                set(map(tuple, np.sort(b.faces[labels == 3], axis=1))),
            )
            np.testing.assert_array_equal(m[: len(t)], r)
            self.assertAlmostEqual(b.volumes.sum() / a.volumes.sum(), 1)
            spacing = load_json(dest / "prisms.json")["wall_spacing"]
            self.assertEqual(spacing["face_coverage"], 1.0)
            report["min_jacobian"] = 0.49
            _write_json(dest / "insertion.json", report)
            manifest = load_json(dest / "manifest.json")
            manifest["sha256"]["insertion.json"] = _hash(dest / "insertion.json")
            _write_json(dest / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "insertion replay"):
                check(dest)

    @unittest.skipUnless(find_spec("igl") and find_spec("scipy"), "requires libigl and SciPy")
    def test_cfd_rejection_and_alternative_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_json(EXAMPLES / "regrid-tube.json")
            for section in cfg["geometry"]["stations"]:
                section.pop("thickness")
            _write_json(root / "tube.json", cfg)
            src = root / "mesh"
            build(root / "tube.json", src)
            controls = load_json(EXAMPLES / "insert-layers.json")
            for method in ("spring", "rbf", "elasticity", "diffusion"):
                controls["insertion"]["method"] = method
                record = export(src, controls, root / method)
                self.assertEqual(record["solid_cells"], 0)
                self.assertEqual(record["method"], method)
            controls["insertion"]["min_jacobian"] = 0.95
            with self.assertRaisesRegex(ValueError, "swept Jacobian"):
                export(src, controls, root / "failed")
            self.assertFalse((root / "failed").exists())
            controls["insertion"]["max_cells"] = 1
            with self.assertRaisesRegex(ValueError, "max_cells"):
                export(src, controls, root / "failed")
