"""Consistent mass projection and conservative reaction on nonmatching P1 triangles."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.interface_transfer import example, export, verify
from eonmesh.mortar import assemble

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(find_spec("igl") and find_spec("scipy"), "requires libigl and SciPy")
class MortarTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        self.f = np.array([[0, 1, 2], [0, 2, 3]])
        self.s = np.array([[0, 3, 1], [1, 3, 2]])

    def test_diagonals_and_nonaffine_adjoint(self):
        op = assemble(self.p, self.f, self.p, self.s)
        self.assertEqual(op.audit["overlapping_pairs"], 4)
        M = op.mass.toarray()
        expected = np.array([[4, 1, 2, 1], [1, 2, 1, 0], [2, 1, 4, 1], [1, 0, 1, 2]]) / 24
        np.testing.assert_allclose(M, expected)
        np.testing.assert_allclose(op.primal(self.p), self.p, atol=1e-14)
        # Only the opposite corner of each solid triangle carries the 1-DOF hat.
        np.testing.assert_allclose(op.cross.toarray()[0, 2], 1 / 48)
        loads = op.nodal_forces(np.array([[6.0, 3.0, -6.0]] * 2))
        np.testing.assert_allclose(loads.sum(axis=0), [6, 3, -6])
        np.testing.assert_allclose(
            op.reaction(loads), -np.outer([1, 2, 1, 2], [1, 0.5, -1]), atol=1e-14
        )
        rng = np.random.default_rng(73)
        u = rng.normal(size=(5, 4, 3))
        f = rng.normal(size=u.shape)
        uf, fs, rows = op.apply(u, f)
        self.assertLess(max(row["max_relative_error"] for row in rows), 1e-14)
        for d, g in ((u, uf), (u**2, op.primal(u**2))):
            np.testing.assert_allclose(
                (d * fs).sum(axis=(1, 2)), -(g * f).sum(axis=(1, 2)), atol=1e-13
            )
        self.assertGreater(np.linalg.norm(uf - u), 0.1)

    def test_translated_tilted_and_refined(self):
        p = (self.p @ np.array([[1.0, 2.0, 1.0], [3.0, -1.0, 4.0], [2.0, 1.0, 0.0]])) * 1e-3 + [
            0.1,
            0.02,
            0.04,
        ]
        q = np.vstack((p, 0.2 * p[0] + 0.8 * p[2]))
        s = np.array([[1, 0, 4], [2, 1, 4], [3, 2, 4], [0, 3, 4]])
        op = assemble(p, self.f, q, s)
        self.assertEqual(op.audit["overlapping_pairs"], 4)
        np.testing.assert_allclose(op.primal(q), p, atol=1e-13)
        np.testing.assert_allclose(op.reaction(np.zeros_like(p)), np.zeros_like(q))
        self.assertEqual(op.apply(q * 0, p * 0)[2][0]["max_relative_error"], 0)

    def test_gap_duplicate_reversal_and_invalid_fields(self):
        p, f, s = self.p, self.f, self.s
        for x, t in [
            (p, s[:, ::-1]),
            (p, np.vstack((s, s[0]))),
            (p + [0.0, 0.0, 1e-6], s),
            (p[:3], np.array([[0, 2, 1]])),
            (p, s * 1.0),
            (p, s[:1]),
        ]:
            with self.subTest(t=t.tolist()), self.assertRaises(ValueError):
                assemble(p, f, x, t)
        with self.assertRaisesRegex(ValueError, "budget"):
            assemble(p, f, p, s, max_pairs=2)
        op = assemble(p, f, p, s)
        for q in (np.full_like(p, np.nan), p[:2], np.stack([p, p]), p.astype(complex)):
            with self.subTest(shape=q.shape), self.assertRaises(ValueError):
                op.apply(p, q)

    def test_fsi_and_rehashed_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(EXAMPLES / "regrid-tube.json", root / "mesh")
            src = root / "trace.npz"
            example(root / "mesh", src)
            dest = root / "out"
            receipt = export(src, dest)
            self.assertEqual(receipt, verify(src, dest))
            self.assertEqual(receipt["solid_faces"], 3 * receipt["fluid_faces"])
            path = dest / "transfer.npz"
            with np.load(path) as data:
                fields = dict(data)
            fields["solid_force_N"][0, 0, 1] += 1
            np.savez(path, **fields)
            receipt["sha256"][path.name] = _hash(path)
            _write_json(dest / "interface.json", receipt)
            with self.assertRaisesRegex(ValueError, "transferred fields"):
                verify(src, dest)
