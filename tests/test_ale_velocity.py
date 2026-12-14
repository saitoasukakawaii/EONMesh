import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import ale_velocity as ale
from eonmesh.bundle import _hash


def fixture():
    # Same outer tetrahedron; different reference and current interior
    # points. The source/target tetrahedral decompositions are nonnested.
    outer = np.vstack((np.zeros(3), np.eye(3)))
    X = np.vstack((outer, [.2, .2, .2]))
    Y = np.vstack((outer, [.31, .18, .22]))
    t = []
    for i in range(4):
        cell = [j for j in range(4) if j != i] + [4]
        if np.linalg.det(X[cell[1:]] - X[cell[0]]) < 0:
            cell[0], cell[1] = cell[1], cell[0]
        t.append(cell)
    t = np.asarray(t)
    x = X * [1.3, .9, 1.1] + [.03, -.02, .01]
    y = Y * [1.3, .9, 1.1] + [.03, -.02, .01]
    x[4] += [.04, -.03, .01]
    y[4] += [-.05, .04, -.02]
    return X, x, t, Y, y, t.copy()


def affine(x):
    return np.column_stack((1e4 * (1 + x[:, 0] - 2 * x[:, 1]),
                            1e-10 * (2 + x[:, 2]), np.zeros(len(x))))


@unittest.skipUnless(find_spec("scipy"), "requires SciPy overlap geometry")
class AleVelocityTests(unittest.TestCase):
    def test_affine_current_oracle_and_independent_integrals(self):
        args = fixture()
        v = affine(args[1])
        cfg = {"density": 1060.0}
        out, lam, report = ale.project_velocity(*args, v, cfg)
        np.testing.assert_allclose(out[:, 0], affine(args[4])[:, 0], rtol=1e-10, atol=1e-6)
        np.testing.assert_allclose(out[:, 1], affine(args[4])[:, 1], rtol=1e-10, atol=1e-20)
        np.testing.assert_array_equal(out[:, 2], 0.0)
        np.testing.assert_array_equal(out[:4], v[:4])
        # Independent analytic integral over the unchanged deformed
        # outer tetrahedron; affine field mean is vertex mean.
        outer = args[1][:4]
        volume = abs(np.linalg.det(outer[1:] - outer[0])) / 6
        expected = 1060.0 * volume * affine(outer).mean(axis=0)
        np.testing.assert_allclose(report["after"]["momentum"], expected, rtol=1e-10)
        self.assertAlmostEqual(report["after"]["mass"], 1060.0 * volume, places=10)
        self.assertNotAlmostEqual(report["before"]["min_jacobian"],
                                  report["after"]["min_jacobian"])
        with patch.object(ale.p1, "project", side_effect=AssertionError("must not solve")):
            with patch("scipy.sparse.linalg.splu", side_effect=AssertionError("must not factor")):
                verified = ale.audit_velocity(*args, v, out, lam, cfg)
        self.assertLess(max(verified["normalized_free_row_residual"]), 1e-10)
        self.assertLess(max(verified["current_momentum_relative_error"]), 1e-10)

    def test_nonaffine_interior_conservation_and_tamper(self):
        args = fixture()
        v = np.zeros((5, 3))
        v[4] = [10., 1e-14, -3.]
        out, lam, _ = ale.project_velocity(*args, v)
        np.testing.assert_array_equal(out[:4], v[:4])
        np.testing.assert_allclose(out[4], v[4], rtol=1e-10, atol=0)
        forged = out.copy()
        forged[4, 1] *= 1.01
        with self.assertRaisesRegex(ValueError, "momentum"):
            ale.audit_velocity(*args, v, forged, lam)
        bad_lam = lam.copy()
        bad_lam[0, 1] += .1
        with self.assertRaisesRegex(ValueError, "residual"):
            ale.audit_velocity(*args, v, out, bad_lam)

    def test_numbering_independent_boundary_identity(self):
        X, x, t, Y, y, u = fixture()
        order = np.array([4, 2, 0, 3, 1])
        reverse = np.argsort(order)
        v = affine(x)
        out, _, _ = ale.project_velocity(X, x, t, Y[order], y[order],
                                         reverse[u], v)
        expected = affine(y[order])
        np.testing.assert_allclose(out[:, 0], expected[:, 0], rtol=1e-10, atol=1e-6)
        np.testing.assert_allclose(out[:, 1], expected[:, 1], rtol=1e-10, atol=1e-20)

    def test_changed_traces_and_invalid_jacobian(self):
        args = list(fixture())
        v = affine(args[1])
        changed = args[4].copy()
        changed[0, 0] -= .01
        with self.assertRaisesRegex(ValueError, "current exterior trace"):
            ale.project_velocity(*args[:4], changed, args[5], v)
        changed = args[4].copy()
        changed[4] = changed[0] + [1e-4, 1e-4, 1e-4]
        with self.assertRaisesRegex(ValueError, "Jacobian"):
            ale.project_velocity(*args[:4], changed, args[5], v, {"min_jacobian": .01})
        with self.assertRaises(ValueError):
            ale.project_velocity(*args, v, {"density": True})
        with self.assertRaisesRegex(ValueError, "budget"):
            ale.project_velocity(*args, v, {"max_pairs": 1})

    def test_npz_identity_and_rehashed_velocity_corruption(self):
        X, x, t, Y, y, u = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target, out = root / "source.npz", root / "target.npz", root / "result"
            np.savez(source, format=np.array(1), reference_points=X, current_points=x,
                     cells=t, velocity=affine(x))
            np.savez(target, format=np.array(1), reference_points=Y, current_points=y, cells=u)
            report = ale.export(source, target, out)
            verified = ale.verify(source, target, out)
            self.assertEqual(verified["velocity_sha256"], report["velocity_sha256"])
            self.assertFalse(verified["native_restart_compatible"])
            path = out / "velocity.npz"
            with np.load(path, allow_pickle=False) as f:
                saved = {k: f[k] for k in f.files}
            saved["velocity"][4, 1] += 1e-11
            np.savez_compressed(path, **saved)
            with self.assertRaisesRegex(ValueError, "identity"):
                ale.verify(source, target, out)
            receipt = out / "ale-velocity.json"
            changed = json.loads(receipt.read_text())
            changed["velocity_sha256"] = _hash(path)
            receipt.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "momentum"):
                ale.verify(source, target, out)
