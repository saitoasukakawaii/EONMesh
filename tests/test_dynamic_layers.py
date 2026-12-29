import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import layer_cycle, layer_insertion
from eonmesh.bundle import build
from eonmesh.partition import _load
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _slab(n):
    # Fixed top and bottom, followed by intermediate nodes.
    z = np.r_[0.0, 1.0, np.arange(1, n) / n]
    p = np.column_stack(
        (np.tile([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], (len(z), 1)), np.repeat(z, 3))
    )
    t = []
    for low, high in zip(np.argsort(z)[:-1], np.argsort(z)[1:]):
        a, b, c = 3 * low + np.arange(3)
        u, v, w = 3 * high + np.arange(3)
        t.extend([[a, b, c, w], [a, v, b, w], [a, u, v, w]])
    return p, np.array(t), np.full(len(t), 10)


class DynamicTests(unittest.TestCase):
    def test_no_oscillation(self):
        opt = layer_cycle.settings(dict(target_first_m=1.0, min_layers=1, max_layers=4))
        self.assertEqual(layer_cycle._choose(3, 4.1, 1, opt)[0], 4)
        self.assertEqual(layer_cycle._choose(4, 3.1, 1, opt)[0], 4)
        self.assertEqual(layer_cycle._choose(4, 2.9, 1, opt)[0], 3)
        self.assertEqual(layer_cycle._choose(1, 1.3, 1, opt)[0], 1)
        for bad in (dict(target_first_m=0), dict(split_above=1), dict(min_layers=False)):
            with self.assertRaises(ValueError):
                layer_cycle.settings({"target_first_m": 1, **bad})

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy")
    def test_projection_only_in_stack(self):
        for n, m in ((2, 3), (3, 2)):
            old, new = _slab(n), _slab(m)
            f = np.ones((3 * n, 2)) * [1.0, 3.0]
            x, d, log = layer_cycle._transfer(old, new, 0, 6, old[0], f, 1000)
            np.testing.assert_allclose(x, new[0], atol=1e-12)
            np.testing.assert_allclose(d, np.ones((3 * m, 2)) * [1.0, 3.0])
            self.assertEqual(log["p1"]["fixed_nodes"], 6)
        with self.assertRaisesRegex(ValueError, "budget|pairs"):
            layer_cycle._transfer(old, new, 0, 6, None, f, 1)

    @unittest.skipUnless(find_spec("scipy") and find_spec("igl"), "requires libigl and SciPy")
    def test_insert_hold_remove_replay_and_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, source, dest = root / "tet", root / "inserted", root / "result"
            build(EXAMPLES / "regrid-tube.json", base)
            layer_insertion.export(base, load_json(EXAMPLES / "insert-layers.json"), source)
            x, _, _, a, labels, _ = _load(source)
            ids = np.unique(a.faces[labels == 3])
            d = np.zeros((3, len(ids), 3))
            d[0, :, 1:] = 0.04 * x[ids, 1:]
            d[1, :, 1:] = 0.035 * x[ids, 1:]
            motion = root / "move.npz"
            opt = load_json(EXAMPLES / "dynamic-layers.json")
            np.savez(motion, thickness_m=[0.00015, 0.00014, 0.0001], node_ids=ids, displacement_m=d)
            report = layer_cycle.export(source, motion, opt, dest)
            self.assertEqual([v["after"] for v in report["frames"]], [4, 4, 3])
            self.assertEqual(report["changes"], 2)
            for row in report["frames"]:
                c = row["swept_contact"]
                self.assertGreater(c["stack"]["triangles"], c["pre_insertion"]["triangles"])
            self.assertEqual(layer_cycle.verify(source, motion, dest), report)
            np.testing.assert_allclose(_load(dest / "mesh")[0], x, atol=1e-15)
            path = root / "one.npz"
            np.savez(path, thickness_m=[0.0001], nodal=x)
            layer_cycle.export(dest, path, opt, root / "continued")
            np.savez(path, thickness_m=[0.0001])
            layer_cycle.export(root / "continued", path, opt, root / "again")
            with np.load(root / "again" / "state.npz") as z:
                np.testing.assert_array_equal(z["nodal"], x)
            with self.assertRaisesRegex(ValueError, "swept Jacobian"):
                layer_cycle.export(source, motion, dict(opt, min_jacobian=0.95), root / "reject")
            self.assertFalse((root / "reject").exists())

    @unittest.skipUnless(find_spec("scipy") and find_spec("igl"), "requires libigl and SciPy")
    def test_material_density_after_count_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, source, dest = root / "tet", root / "inserted", root / "result"
            build(EXAMPLES / "regrid-tube.json", base)
            layer_insertion.export(base, load_json(EXAMPLES / "insert-layers.json"), source)
            _, _, r, a, _, _ = _load(source)
            rho = np.column_stack((np.where(r == 10, 2, 3), np.arange(len(r)) + 0.4))
            motion = root / "motion.npz"
            np.savez(motion, thickness_m=[0.00015, 0.00014, 0.0001], cell_density=rho)
            cfg = load_json(EXAMPLES / "dynamic-layers.json")
            report = layer_cycle.export(source, motion, cfg, dest)
            self.assertEqual([row["after"] for row in report["frames"]], [4, 4, 3])
            self.assertEqual(layer_cycle.verify(source, motion, dest), report)
            for row in report["frames"]:
                self.assertLess(row["relative_mass_error"], 1e-12)
            _, _, new_r, b, _, _ = _load(dest / "mesh")
            with np.load(dest / "state.npz") as state:
                for tag in (10, 20):
                    before = a.volumes[r == tag] @ rho[r == tag]
                    after = b.volumes[new_r == tag] @ state["cell_density"][new_r == tag]
                    np.testing.assert_allclose(after, before, rtol=1e-12, atol=0)
