import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh.bundle import build
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.tet_improve import export, improve, settings, verify
from tests.test_edge_coarsening import fixture


class ImproveTests(unittest.TestCase):
    def test_stage_budgets(self):
        for invalid in (
            {"operations": []},
            {"operations": ["flip", "flip"]},
            {"search": False},
            {"require_target": 1},
            {"smoothing": {"passes": 4}},
            {"target": 0.001},
        ):
            with self.assertRaises(ValueError):
                settings(invalid)

    def test_strict_target(self):
        p, t, r = fixture()
        with self.assertRaisesRegex(ValueError, "below requested target"):
            improve(
                p,
                t,
                r,
                np.arange(100, 104),
                dict(operations=["smooth"], target=1.0, require_target=True),
            )

    def test_contraction_and_smoothing(self):
        p, t, r = fixture()
        tags = np.arange(100, 104)
        (x, t2, _, _, new), row = improve(p, t, r, tags, {"operations": ["collapse"]})
        self.assertEqual(row["edits"]["collapse"], 1)
        self.assertEqual(len(t2), 4)
        self.assertEqual(set(tags), set(new))
        x[4] = x[4] * 0.2 + x[0] * 0.8
        (moved, _, _, _, _), row = improve(
            x, t2, r[:4], new, dict(operations=["smooth"], target=0.9)
        )
        np.testing.assert_array_equal(x[:4], moved[:4])
        self.assertGreater(row["edits"]["smooth"], 0)

    def test_interior_edge_insertion(self):
        p = np.array(
            [[0.0, 0.0, -4], [0.0, 0.0, 4], [1.0, 0.0, 0], [-0.5, 0.866, 0], [-0.5, -0.866, 0]]
        )
        c = np.array([[0, 1, 2, 3], [0, 1, 3, 4], [0, 1, 4, 2]])
        r = np.full(3, 10)
        tags = np.repeat([101, 102, 103], 2)
        old = analyze(p, c, r)
        (x, t, _, a, new), report = improve(p, c, r, tags, dict(operations=["insert"], target=0.9))
        self.assertEqual(report["edits"]["insert"], 1)
        self.assertEqual(len(t), 6)
        self.assertGreater(a.mean_ratio.min(), old.mean_ratio.min())
        self.assertAlmostEqual(a.volumes.sum(), old.volumes.sum())
        self.assertEqual(
            {tuple(sorted(k)): v for k, v in zip(old.faces, tags)},
            {tuple(sorted(k)): v for k, v in zip(a.faces, new)},
        )
        np.testing.assert_array_equal(x[-1], np.zeros(3))
        np.testing.assert_array_equal(x[:-1], p)

    def test_integrated_fsi_and_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            source, out = Path(temp) / "input", Path(temp) / "output"
            build(Path(__file__).parents[1] / "examples" / "wcn-fsi.json", source)
            result = export(source, {}, out)
            self.assertGreater(result["edits"]["flip"], 0)
            self.assertEqual(result, verify(source, out))
            for k, before in result["before"].items():
                after = result["after"][k]
                for name in ("min", "p05", "mean"):
                    self.assertGreaterEqual(
                        after["mean_ratio"][name] + 1.0e-12, before["mean_ratio"][name]
                    )
            receipt = out / "improvement.json"
            data = load_json(receipt)
            data["edits"]["flip"] += 1
            receipt.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "receipt"):
                verify(source, out)
