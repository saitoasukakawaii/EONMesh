"""Current-coordinate conservative transfer and substepped motion."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.ale_regrid import export, frames, settings, verify
from eonmesh.bundle import build
from eonmesh.partition import _load
from eonmesh.quality import analyze
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).parents[1] / "examples"


@unittest.skipUnless(
    all(find_spec(k) for k in ("igl", "tetgen", "scipy")), "requires surface and SciPy"
)
class RegridTests(unittest.TestCase):
    def setUp(self):
        self.p = np.vstack((np.eye(4)[:, 1:], [0.25, 0.25, 0.25]))
        self.c = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
        self.r = np.full(4, 10)
        self.tags = np.full(4, 3)
        self.ids = np.array([1])
        self.d = np.array([[[-0.6, 0, 0]], [[0.0, 0, 0]]])
        self.args = (self.p, self.c, self.r, self.tags, self.ids, self.d)
        self.cfg = load_json(EXAMPLES / "regrid-controls.json")

    def test_transfer_and_return_to_source_boundary(self):
        original = self.p.copy()
        fields = np.column_stack((self.p, self.p * 2 + 3))
        density = np.column_stack((np.arange(4) + 1.0, np.full(4, 3.0)))
        result = list(frames(*self.args, self.cfg, nodal=fields, cell_density=density))
        self.assertEqual(len(result), 2)
        for state, step in result:
            self.assertEqual(step["remeshes"], 1)
            self.assertEqual(len(state.cells), 1)
            np.testing.assert_allclose(state.nodal, fields[:4])
            volume = analyze(state.points, state.cells, state.regions).volumes
            np.testing.assert_allclose(volume @ state.cell_density, [2.5 / 6, 3.0 / 6])
        np.testing.assert_array_equal(result[-1][0].points, original[:4])
        np.testing.assert_array_equal(self.p, original)

    def test_failure_modes(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            list(frames(*self.args, {**self.cfg, "max_remeshes": 0}))
        with self.assertRaises(ValueError):
            list(frames(*self.args, self.cfg, nodal=np.array([0.0, 0.0, 0.0, 0.0, 1.0])))
        with self.assertRaisesRegex(ValueError, "motion input"):
            list(frames(*self.args[:4], np.array([4]), self.d, self.cfg))
        with self.assertRaises(ValueError):
            settings({"min_jacobian": 1.1})
        with self.assertRaises(ValueError):
            list(frames(*self.args[:5], self.d * 2, self.cfg))

    def test_fsi_replay_and_field_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            build(EXAMPLES / "regrid-tube.json", source)
            p, t, r, a, _, _ = _load(source)
            ids = np.unique(a.faces)
            d = np.zeros((1, len(ids), 3))
            d[0, :, 0] = -0.6 * p[ids, 0]
            first, second = root / "one", root / "two"
            np.savez(root / "a.npz", node_ids=ids, displacement_m=d)
            report = export(source, root / "a.npz", self.cfg, first)
            self.assertEqual(report, verify(source, root / "a.npz", first))
            self.assertEqual(report["frames"][0]["remeshes"], 1)
            with np.load(first / "state.npz") as z:
                target = z["boundary_nodes"]
            np.savez(root / "b.npz", node_ids=target, displacement_m=-d)
            follow = export(first, root / "b.npz", self.cfg, second)
            self.assertEqual(follow, verify(first, root / "b.npz", second))
            self.assertEqual(follow["prior_state_sha256"], report["state_sha256"])
            x, c, m, b, _, _ = _load(second / "mesh")
            np.testing.assert_allclose(x[target], p[ids])
            self.assertEqual(int((a.neighbors >= 0).sum()), int((b.neighbors >= 0).sum()))
            self.assertEqual(set(m), {10, 20})
