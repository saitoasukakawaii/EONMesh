"""Independent polynomial, transition and manufactured Tet10 checks."""

import itertools
import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import adaptive_tet10, cli, quadratic_tet
from eonmesh import tet10_fe as fe
from eonmesh import tet10_integrals as integral
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.schema import load_json
from eonmesh.tet10_quality import EDGE_ORDER

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def operator(arrays, name):
    from scipy.sparse import csr_matrix

    return csr_matrix(
        tuple(arrays[name + "_" + part] for part in ("data", "indices", "indptr")),
        shape=tuple(arrays[name + "_shape"]),
    )


def reference():
    p = np.eye(4)[:, 1:]
    return np.vstack([p, p[np.asarray(EDGE_ORDER)].mean(axis=1)])


def mesh(points, con):
    return meshio.Mesh(
        points,
        [("tetra" if con.shape[1] == 4 else "tetra10", con)],
        cell_data={"RegionID": [np.full(len(con), 10)]},
    )


@unittest.skipUnless(find_spec("scipy"), "requires sparse assembly")
class FiniteElementTests(unittest.TestCase):
    def test_p1_value_and_gradient_rates_for_uniform_cube_refinement(self):
        previous = None
        for n in (2, 4, 8):
            p = np.indices((n + 1,) * 3).reshape(3, -1).T / n
            start = np.ravel_multi_index(np.indices((n,) * 3).reshape(3, -1), (n + 1,) * 3)
            cells = []
            for strides in itertools.permutations([(n + 1) ** 2, n + 1, 1]):
                t = start[:, None] + np.cumsum([0, *strides])
                if np.linalg.det(p[t[0, 1:]] - p[t[0, 0]]) < 0:
                    t = t[:, [1, 0, 2, 3]]
                cells.append(t)
            t = np.vstack(cells)
            row = fe.assemble(mesh(p, t), None, {})[-1]["solve"]
            error = np.array([row["poisson_value_rms"], row["poisson_scaled_gradient_rms"]])
            if previous is not None:
                np.testing.assert_allclose(previous / error, [4.0, 2.0], rtol=1e-11)
            previous = error
            if n == 2:
                x, ten, *_ = quadratic_tet.elevate(p, t, np.full(len(t), 10))
                row = fe.assemble(mesh(x, ten), None, {})[-1]["solve"]
                self.assertGreater(row["interior_dofs"], 0)
                self.assertLess(row["poisson_value_rms"], 1e-13)
                self.assertLess(row["poisson_scaled_gradient_rms"], 1e-12)

    def test_simplex_moments_and_quadratic_coordinates(self):
        for dim in (2, 3):
            for order in (2, 3, 4, 6):
                w, b, _ = integral.rule(dim, order, False)
                self.assertTrue((w > 0).all())
                n = 2 * order - 1
                for powers in itertools.product(range(n + 1), repeat=dim):
                    if sum(powers) > n:
                        continue
                    expected = math.prod(map(math.factorial, powers)) / math.factorial(
                        dim + sum(powers)
                    )
                    value = w @ np.prod(b[:, 1:] ** powers, axis=1)
                    self.assertAlmostEqual(value / expected, 1.0, places=12)
                _, shape, grad = integral.rule(dim, order, True)
                p = reference() if dim == 3 else reference()[[0, 1, 2, 4, 5, 6], :2]
                np.testing.assert_allclose(shape @ p, b[:, 1:], atol=2e-15)
                np.testing.assert_allclose(
                    grad.transpose(0, 2, 1) @ p, np.tile(np.eye(dim), (len(w), 1, 1)), atol=2e-15
                )

    def test_affine_mass_signed_integrals_and_independent_tet4_stiffness(self):
        p = reference()
        con = np.arange(10)[None]
        _, files, row = fe.assemble(mesh(p, con), None, {})
        arrays = files["operators.npz"]
        self.assertEqual(row["negative_basis_integrals"], 4)
        self.assertAlmostEqual(row["volume_m3"], 1 / 6)
        self.assertLess(row["solve"]["poisson_value_rms"], 2e-15)
        M = operator(arrays, "mass").toarray()
        self.assertGreater(np.linalg.eigvalsh(M).min(), 0)
        np.testing.assert_allclose(M.sum(axis=1), np.r_[np.full(4, -1 / 120), np.full(6, 1 / 30)])
        _, files, row = fe.assemble(mesh(p, con), None, dict(field_order="linear"))
        linear = files["operators.npz"]
        grad = np.vstack([-np.ones(3), np.eye(3)])
        np.testing.assert_allclose(
            operator(linear, "stiffness").toarray(), grad @ grad.T / 6, atol=2e-15
        )
        np.testing.assert_allclose(
            operator(linear, "mass").toarray(), (np.eye(4) + 1) / 120, atol=2e-15
        )
        self.assertGreater(row["solve"]["poisson_value_rms"], 0.1)
        _, plain, _ = fe.assemble(mesh(p[:4], np.arange(4)[None]), None, dict(solve=False))
        for name in ("mass", "stiffness"):
            np.testing.assert_allclose(
                operator(plain["operators.npz"], name).toarray(),
                operator(linear, name).toarray(),
                atol=3e-15,
            )

    def test_quadratic_shear_independent_volume_and_adaptive_stiffness(self):
        p = reference()
        # q(x,y,z)=(x,y,z*(1+1.7*x)), det Dq=1+1.7*x
        p[:, 2] *= 1 + 1.7 * p[:, 0]
        cells = np.arange(10)[None]
        data = mesh(p, cells)
        with self.assertRaisesRegex(ValueError, "stiffness quadrature unresolved"):
            fe.assemble(data, None, dict(max_order=4, tolerance=1e-12))
        _, _, row = fe.assemble(
            data, None, dict(max_order=4, tolerance=1e-12, require_convergence=False)
        )
        self.assertEqual(row["unresolved_quadrature"], 1)
        _, files, row = fe.assemble(data, None, dict(max_order=20, tolerance=1e-10))
        self.assertAlmostEqual(row["volume_m3"], (1 + 1.7 / 4) / 6)
        self.assertAlmostEqual(row["regions"]["10"]["boundary_volume_m3"], (1 + 1.7 / 4) / 6)
        self.assertGreater(row["max_quadrature_order"], 4)
        # Exact bilinear form K(z,z) = volume for the physical z-coordinate.
        K = operator(files["operators.npz"], "stiffness")
        self.assertAlmostEqual(p[:, 2] @ K @ p[:, 2], row["volume_m3"])
        self.assertLess(row["relative_geometry_flux_error"], 1e-12)
        p[4] = [1.5, 0.0, 0.0]
        with self.assertRaisesRegex(ValueError, "mapping"):
            fe.assemble(data, None, {})

    def test_mixed_trace_and_invalid_master(self):
        p = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        )
        t = np.array([[0, 1, 2, 3], [1, 0, 2, 4]])
        for region in (10, 20):
            elevated, _, records, _ = adaptive_tet10.elevate(
                p,
                t,
                [10, region],
                [3] * (6 if region == 10 else 7),
                [[1, 3]],
                [[0.53, 0.01, 0.5]],
                {"max_chord_error_m": 0.01},
            )
            _, files, row = fe.assemble(elevated, records, {})
            self.assertEqual(row["transition_edges"], 3 if region == 10 else 0)
            self.assertEqual(len(row["regions"]), 1 if region == 10 else 2)
            self.assertLess(max(x["relative_flux_error"] for x in row["regions"].values()), 1e-12)
            P = operator(files["operators.npz"], "prolongation")
            free = files["operators.npz"]["independent"]
            np.testing.assert_allclose(P @ elevated.points[free], elevated.points)
            if region == 10:
                records["masters"][0, 0] = 4
                with self.assertRaisesRegex(ValueError, "differ from"):
                    fe.assemble(elevated, records, {})
                elevated.points[records["slaves"][0], 2] += 1e-4
                with self.assertRaisesRegex(ValueError, "curved edge"):
                    fe.assemble(elevated, None, {})
            else:
                block = elevated.cells[0].data
                block[1, [4, 5]] = block[1, [5, 4]]
                with self.assertRaisesRegex(ValueError, "disagree"):
                    fe.assemble(elevated, records, {})

    def test_real_archives_rhs_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, high, uniform, out = [
                Path(tmp) / x for x in ("source", "mixed", "uniform", "result")
            ]
            build(EXAMPLES / "regrid-tube.json", src)
            adaptive_tet10.export(src, {"max_chord_error_m": 0.00002}, high)
            quadratic_tet.export(src, uniform)
            row = fe.export(src, high, {}, out)
            self.assertEqual(fe.verify(src, high, out), row)
            self.assertGreater(row["solve"]["interior_dofs"], 0)
            self.assertLess(row["relative_field_flux_defect"], 1e-10)
            path = out / "operators.npz"
            with np.load(path, allow_pickle=False) as z:
                arrays = dict(z)
            v = arrays["poisson_solution"]
            inside = np.setdiff1d(np.arange(len(v)), arrays["dirichlet"])
            res = operator(arrays, "stiffness") @ v - arrays["poisson_rhs"]
            np.testing.assert_allclose(res[inside], 0, atol=1e-15)
            linear = fe.export(src, high, {"field_order": "linear"}, Path(tmp) / "linear")
            self.assertLess(linear["independent_dofs"], row["independent_dofs"])
            self.assertGreater(linear["relative_field_flux_defect"], 1e-3)
            self.assertLess(linear["relative_geometry_flux_error"], 1e-10)
            args = [str(src), str(uniform)]
            dest = str(Path(tmp) / "unif-fe")
            self.assertEqual(cli.main(["tet10-fe", *args, "-o", dest]), 0)
            self.assertEqual(cli.main(["tet10-fe-check", *args, dest]), 0)
            self.assertLess(
                load_json(Path(dest) / "elements.json")["solve"]["poisson_value_rms"], 1e-13
            )
            arrays["stiffness_data"][0] *= 1.1
            np.savez(path, **arrays)
            row["sha256"][path.name] = _hash(path)
            _write_json(out / "elements.json", row)
            with self.assertRaisesRegex(ValueError, "arrays differ"):
                fe.verify(src, high, out)


class SettingsTests(unittest.TestCase):
    def test_bad_controls(self):
        for cfg in [
            dict(field_order="cubic"),
            dict(max_order=3),
            dict(max_order=True),
            dict(tolerance=-1),
            dict(require_convergence=1),
            dict(solve=None),
        ]:
            with self.assertRaises(ValueError):
                fe.settings(cfg)
