import tempfile
import unittest
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

import numpy as np

from eonmesh import surface_front, tet_ring
from eonmesh.bundle import build, check
from eonmesh.cavity import oriented
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.tet_improve_kernel import improve

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class InteriorTests(unittest.TestCase):
    def test_ring_and_conflicting_diagonals(self):
        for n in [4, 5, 6]:
            a = np.arange(n) * 2 * np.pi / n
            p = np.vstack(
                ([0, 0, -1.8], [0, 0, 1.8], np.column_stack((np.cos(a), np.sin(a), np.zeros(n))))
            )
            t = np.array([[0, 1, j + 2, (j + 1) % n + 2] for j in range(n)])
            r = np.full(n, 10)
            old = analyze(p, t, r)
            (x, c, m, q, tags), row = improve(
                p, t, r, np.arange(1, 2 * n + 1), dict(operations=["ring"], target=1, passes=1)
            )
            self.assertEqual(row["edits"]["ring"], 1)
            self.assertEqual(len(c), 2 * (n - 2))
            self.assertGreater(q.mean_ratio.min(), old.mean_ratio.min())
            self.assertAlmostEqual(q.volumes.sum(), old.volumes.sum())
            self.assertEqual(set(tags), set(range(1, 2 * n + 1)))
            self.assertIsNone(
                tet_ring.replace(p, (0, 1), t, set(combinations(range(n + 2), 2)), 0.01)
            )
            self.assertIsNone(tet_ring.replace(p, (0, 1), t[:-1], set(), 0.01))
            r[0] = 20
            interface = analyze(p, t, r)
            self.assertEqual(
                improve(p, t, r, np.full(len(interface.faces), 3), dict(operations=["ring"]))[1][
                    "edits"
                ]["ring"],
                0,
            )

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy")
    def test_front_and_cavity_preserve_all_boundary_triangles(self):
        from scipy.spatial import Delaunay

        for name, seed in [("front", 3), ("cavity", 0)]:
            x = np.random.default_rng(seed).uniform(-1.0, 1.0, (10, 3)).round(2)
            t = oriented(x, Delaunay(x).simplices)
            r = np.full(len(t), 10)
            a = analyze(x, t, r)
            tags = np.arange(1, len(a.faces) + 1)
            (p, c, _, b, new), rec = improve(
                x, t, r, tags, dict(operations=[name], target=0.5, passes=1, search=6)
            )
            self.assertGreater(rec["edits"][name], 0)
            self.assertGreater(b.mean_ratio.min(), a.mean_ratio.min())
            self.assertGreaterEqual(b.mean_ratio.mean(), a.mean_ratio.mean())
            np.testing.assert_array_equal(p[: len(x)], x)
            np.testing.assert_array_equal(
                np.sort(b.faces[np.argsort(new)], axis=1), np.sort(a.faces, axis=1)
            )
            self.assertEqual(len(p) - len(x), rec["edits"][name] if name == "front" else 0)
            self.assertAlmostEqual(a.volumes.sum(), b.volumes.sum())


class SeedTests(unittest.TestCase):
    def test_controls(self):
        for cfg in [
            dict(tags=[1, 1]),
            dict(min_points=3, max_points=1),
            dict(growth=True),
            dict(layers=0),
            dict(min_size=2, max_size=1),
            dict(clearance_fraction=0),
        ]:
            with self.assertRaises(ValueError):
                surface_front.settings(cfg)

    @unittest.skipUnless(find_spec("igl") and find_spec("scipy"), "requires libigl and SciPy")
    def test_clearance_rejects_overrun_and_retains_parent(self):
        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        a = analyze(p, np.arange(4)[None], np.array([10]))
        tags = np.arange(1, 5)
        cfg = dict(
            tags=[4], height_fraction=0.15, spacing_fraction=0.12, clearance_fraction=0.05, layers=4
        )
        q, parent, row = surface_front.generate(p, a.faces, tags, cfg)
        self.assertTrue(np.all(q > 0))
        self.assertTrue(np.all(q.sum(axis=1) < 1))
        self.assertTrue(np.all(tags[parent] == 4))
        self.assertLess(len(q), 4)
        self.assertEqual(row["points"], len(q))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            surface_front.generate(p, a.faces, tags, dict(cfg, height_fraction=2.0))
        with self.assertRaisesRegex(ValueError, "unknown"):
            surface_front.generate(p, a.faces, tags, dict(cfg, tags=[9]))

    @unittest.skipUnless(
        all(find_spec(k) for k in ("igl", "scipy", "tetgen")), "requires surface extras"
    )
    def test_build_with_front_before_tetrahedralization(self):
        with tempfile.TemporaryDirectory() as root:
            src = EXAMPLES / "core-improve-fsi.json"
            cfg = load_json(src)
            base = Path(root)
            cfg["geometry"]["path"] = "lumen.obj"
            (base / "lumen.obj").write_bytes((EXAMPLES / "lumen.obj").read_bytes())
            cfg["geometry"]["front_points"] = dict(
                layers=2, spacing_fraction=0.6, height_fraction=0.7
            )
            from eonmesh.bundle_io import _write_json

            _write_json(base / "input.json", cfg)
            result = build(base / "input.json", base / "mesh")
            self.assertEqual(result, check(base / "mesh"))
            d = load_json(base / "mesh" / "manifest.json")
            entry = next(
                v["front_points"] for v in d.values() if isinstance(v, dict) and "front_points" in v
            )
            self.assertGreater(entry["points"], 0)
            self.assertEqual(sum(x["accepted"] for x in entry["layers"]), entry["points"])
