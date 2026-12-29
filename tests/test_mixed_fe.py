import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import mixed_basis as basis
from eonmesh import mixed_fe, profile_sweep
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class BasisTests(unittest.TestCase):
    def test_pyramid_height_integral_matches_independent_tensor_rule(self):
        # A warped, thin five-node transition from a refined branch.
        p = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.1413407, -0.1840366, 0.1897651],
                [0.2700999, 0.0017994, 0.5158683],
                [0.037027, 0.1864626, 0.190384],
                [0.1065045, -0.0003292, 0.2274959],
            ]
        )
        x = np.stack((p, basis.REFERENCE["pyramid"]))
        for k in (3, 6, 11, 16):
            exact = basis.integrate_pyramid(x, k)
            tensor = basis.integrate("pyramid", x, k)
            for a, b in zip(exact, tensor, strict=True):
                np.testing.assert_allclose(a, b, rtol=3e-11, atol=3e-12)
        ids = np.arange(5)[None]
        cfg = load_json(EXAMPLES / "mixed-fe-ridge.json")
        with self.assertRaisesRegex(ValueError, "pyramid 0"):
            mixed_fe._integrate(p, ids, "pyramid", dict(cfg, max_order=10))
        mass, K, fields, _ = mixed_fe._integrate(p, ids, "pyramid", cfg)
        self.assertEqual(fields["QuadratureOrder"].item(), 11)
        self.assertLess(fields["RelativeStiffnessChange"].item(), cfg["tolerance"])
        self.assertAlmostEqual(mass.sum(), fields["Volume_m3"].item())
        high = basis.integrate("pyramid", p[None], 20)[1]
        self.assertLess(np.linalg.norm(K - high) / np.linalg.norm(high), cfg["tolerance"])
        for arg in (dict(max_order=21), dict(pyramid_rule="gauss"), dict(pyramid_rule=True)):
            with self.assertRaises(ValueError):
                mixed_fe.settings(arg)

    def test_geometry_trace_derivatives_and_rank(self):
        affine = np.array([[1.2, 0.25, -0.12], [0.04, 0.9, 0.12], [0.18, 0.002, 1.03]])
        for name, ref in basis.REFERENCE.items():
            with self.subTest(name=name):
                p = ref @ affine + np.array([3.0, 4.0, -0.2])
                q = np.array([[0.13, 0.19, 0.4], [0.2, 0.1, 0.3]])
                n, g = basis.basis(name, q)
                np.testing.assert_allclose(n.sum(axis=1), 1.0)
                np.testing.assert_allclose(g.sum(axis=1), 0.0, atol=1e-14)
                self.assertLess(basis.trace_error(name), 1.0e-14)
                for j, perturb in enumerate(np.eye(3) * 1.0e-6):
                    diff = (
                        basis.basis(name, q + perturb)[0] - basis.basis(name, q - perturb)[0]
                    ) / 2.0e-6
                    np.testing.assert_allclose(diff, g[:, :, j], atol=2e-10)
                M, K = basis.integrate(name, (p - p[0])[None], 4)
                self.assertGreater(np.linalg.eigvalsh(M[0]).min(), 0.0)
                self.assertEqual(np.linalg.matrix_rank(K[0]), len(ref) - 1)
                vol = basis.geometry(name, p, np.arange(len(p))[None])[1][0]
                self.assertAlmostEqual(M.sum() / vol, 1.0)
                np.testing.assert_allclose(p.T @ K[0] @ p, vol * np.eye(3), atol=1.0e-13)

    def test_hex_inversion_away_from_corners_and_inconclusive_control(self):
        bad = np.array(
            [
                [-0.59, -0.09, 0.16],
                [1.04, -0.28, -0.12],
                [0.76, 1.55, -0.25],
                [0.4, 1.15, 0.15],
                [-0.2, 0.14, 1.08],
                [0.46, -0.07, 0.85],
                [0.23, 1.3, 1.47],
                [-0.02, 0.5, 0.86],
            ]
        )
        _, g = basis.basis("hexahedron", basis.REFERENCE["hexahedron"])
        self.assertGreater(np.linalg.det(g.transpose(0, 2, 1) @ bad).min(), 0.0)
        with self.assertRaisesRegex(ValueError, "Hex8 Jacobian"):
            basis.geometry("hexahedron", bad, np.arange(8)[None])
        good = np.array(
            [
                [0.37, -0.53, 0.76],
                [0.91, 0.19, -0.27],
                [1.8, 1.5, 0.01],
                [-0.33, 0.37, 0.39],
                [0.13, 0.36, 1.2],
                [1.32, -0.21, 0.8],
                [1.33, 1.14, 0.76],
                [0.74, 1.08, 0.8],
            ]
        )
        low, vol = basis.geometry("hexahedron", good, np.arange(8)[None])
        self.assertGreater(low[0], 0.0)
        self.assertAlmostEqual(vol[0], basis.integrate("hexahedron", good[None], 4)[0].sum())


@unittest.skipUnless(find_spec("scipy"), "requires SciPy")
class MixedTests(unittest.TestCase):
    def test_tet_pyramid_material_patch_and_input_volume(self):
        x = np.vstack((basis.REFERENCE["pyramid"], [0.2, -1.0, 0.25]))
        m = meshio.Mesh(
            x,
            [("pyramid", [[0, 1, 2, 3, 4]]), ("tetra", [[0, 1, 4, 5]])],
            cell_data={"RegionID": [np.array([10]), np.array([20])]},
        )
        _, _, row = mixed_fe.assemble(m, {})
        self.assertEqual(row["transitions"], {"pyramid/tetra": 1})
        self.assertLess(max(row["regional_flux_error"].values()), 1e-13)
        self.assertIsNone(row["relative_affine_error"])
        m.cell_data["Volume_m3"] = [np.ones(1), np.ones(1)]
        with self.assertRaisesRegex(ValueError, "input cell volume"):
            mixed_fe.assemble(m, {})

    def test_matrices_converge_and_replay_on_twisted_mesh(self):
        from scipy.sparse import csr_matrix

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            src = Path(tmp) / "sweep"
            profile_sweep.export(EXAMPLES / "paved-section.json", src)
            v = src / "volume.vtu"
            cfg = load_json(EXAMPLES / "mixed-fe.json")
            with self.assertRaisesRegex(ValueError, "quadrature"):
                mixed_fe.export(v, dict(cfg, max_order=4, tolerance=1e-12), out)
            self.assertFalse(out.exists())
            row = mixed_fe.export(v, cfg, out)
            self.assertEqual(row, mixed_fe.verify(v, out))
            self.assertGreater(row["transitions"]["hexahedron/wedge"], 0)
            self.assertLess(row["relative_affine_error"], 1.0e-12)
            self.assertEqual(row["unresolved_quadrature"], 0)
            with np.load(out / "operators.npz") as f:
                data = dict(f)
                for name in ["mass", "stiffness"]:
                    op = csr_matrix(
                        tuple(f[name + "_" + k] for k in ("data", "indices", "indptr")),
                        shape=f["shape"],
                    )
                    self.assertEqual((op - op.T).nnz, 0)
                    if name == "mass":
                        self.assertAlmostEqual(op.sum() / row["volume_m3"], 1.0)
                    else:
                        self.assertLess(abs(op @ np.ones(op.shape[0])).max(), 1.0e-13)
            data["mass_data"][0] *= 1.04
            np.savez(out / "operators.npz", **data)
            row["sha256"]["operators.npz"] = _hash(out / "operators.npz")
            _write_json(out / "elements.json", row)
            with self.assertRaisesRegex(ValueError, "arrays differ"):
                mixed_fe.verify(v, out)
