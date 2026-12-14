import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from eonmesh import divergence_projection as dp
from tests.test_ale_velocity import fixture


def solenoidal(x):
    # trace of grad is 2 - 3 + 1 = 0 in the current geometry.
    return np.column_stack((.5 + 2*x[:, 0] + x[:, 1],
                            -3*x[:, 1], x[:, 2] - x[:, 0]))


@unittest.skipUnless(find_spec("scipy"), "requires SciPy P1 geometry and solver")
class DivergenceProjectionTests(unittest.TestCase):
    def test_current_spatial_gradient_and_pressure_moments(self):
        X, x, t, Y, y, u = fixture()
        from eonmesh.quality import analyze
        vol = analyze(y, u, np.full(len(u), 10)).volumes
        field = np.column_stack((2*y[:, 0], 3*y[:, 1], 4*y[:, 2]))
        for mode in ("weak_p1", "cellwise_p0"):
            D, cell = dp._divergence(y, u, vol, mode)
            np.testing.assert_allclose(D @ field.ravel(), 9., atol=1e-12)
            np.testing.assert_allclose(cell @ field.ravel(), 9., atol=1e-12)

    def test_affine_exact_and_rank_deficient_constraints(self):
        args = fixture()
        v = solenoidal(args[1])
        for mode in ("weak_p1", "cellwise_p0"):
            with self.subTest(mode=mode):
                cfg = {"divergence_mode": mode, "density": 1060.}
                out, lam, rec = dp.project(*args, v, cfg)
                np.testing.assert_allclose(out, solenoidal(args[4]), atol=1e-10)
                np.testing.assert_array_equal(out[:4], v[:4])
                self.assertLess(rec["constraint_rank"], rec["constraint_rows"])
                self.assertLess(rec["rms_cell_divergence"], 1e-10)
                self.assertLess(max(rec["momentum_relative_error"]), 1e-10)
                with patch("scipy.sparse.linalg.splu", side_effect=AssertionError("no factor")):
                    with patch.object(dp, "project", side_effect=AssertionError("no solve")):
                        verified = dp.verify(*args, v, out, lam, cfg)
                self.assertLess(verified["normalized_free_row_kkt_error"], 1e-9)

    def test_weak_interior_hat_cancellation_is_not_amplified(self):
        args = fixture()
        source = solenoidal(args[1])
        system = dp._prepare((*args, source), {"divergence_mode": "weak_p1"})
        # For an interior hat, integral(phi * grad(phi)) vanishes.
        # The free block of its weak pressure row is therefore zero
        # in exact arithmetic, even on a distorted current mesh.
        row = system["D"][3 + 4, system["free"]].toarray()
        self.assertLess(np.linalg.norm(row), 1e-12)
        for factor in (1e-7, 1., 1e7):
            with self.subTest(factor=factor):
                result, lam, report = dp.project(*args, factor * source)
                np.testing.assert_allclose(result, factor * solenoidal(args[4]),
                                           rtol=1e-9, atol=1e-11 * factor)
                self.assertLess(report["normalized_divergence_constraint_error"], 1e-9)
                dp.verify(*args, factor * source, result, lam)

    def test_infeasible_boundary_flux_and_momentum(self):
        args = fixture()
        # Nonzero net flux is impossible with a fixed exterior trace,
        # irrespective of the interior node value.
        for mode in ("weak_p1", "cellwise_p0"):
            cfg = {"divergence_mode": mode}
            with self.assertRaisesRegex(ValueError, "infeasible"):
                dp.project(*args, args[1].copy(), cfg)
        # A zero trace with nonzero momentum and only one free node is
        # incompatible with exact cellwise incompressibility.
        v = np.zeros_like(args[1])
        v[4, 0] = 1
        with self.assertRaisesRegex(ValueError, "infeasible"):
            dp.project(*args, v, {"divergence_mode": "cellwise_p0"})

    def test_incompatible_momentum_rejects_before_current_overlap(self):
        args = fixture()
        v = np.zeros_like(args[1])
        v[4, 0] = 1.
        cfg = {"divergence_mode": "cellwise_p0"}
        self.assertTrue(dp.fixed_trace_flux_report(*args[:3], v, cfg)["fixed_trace_compatible"])
        with patch.object(dp.p1, "build_projection", side_effect=AssertionError("no current projection")):
            with self.assertRaises(dp.ConstraintIncompatibilityError) as cm:
                dp.project(*args, v, cfg)
        rec = cm.exception.report
        self.assertEqual(rec["stage"], "before_current_overlap")
        self.assertGreater(rec["numerical_dual_objective"], rec["constraint_tolerance"])
        self.assertLessEqual(rec["dual_stationarity"], rec["dual_stationarity_limit"])
        self.assertAlmostEqual(rec["dual_l1_norm"], 1.)

    def test_numerical_left_null_witness_and_consistent_rows(self):
        from scipy.sparse import csr_matrix
        D = csr_matrix([[1., 0.], [2., 0.], [0., 0.]])
        free = np.array([0, 1])
        x = np.zeros(2)
        for b in (np.array([1., 2., 0.]), np.array([1., 2., 1e-12])):
            dp._constraint_preflight(D, b, free, x, 1e-9)
        with self.assertRaises(dp.ConstraintIncompatibilityError):
            dp._constraint_preflight(D, np.array([1., 3., 0.]), free, x, 1e-9)
        # A full-row-rank system can be satisfied and is not rejected.
        dp._constraint_preflight(csr_matrix(np.eye(2)), np.ones(2), free, x, 1e-9)
        # A wholly prescribed, inconsistent system has no free columns.
        with self.assertRaises(dp.ConstraintIncompatibilityError):
            dp._constraint_preflight(D, np.ones(3), np.empty(0, dtype=int), x, 1e-9)

    def test_fixed_trace_flux_lower_bound_and_early_rejection(self):
        args=fixture()
        from eonmesh.quality import analyze
        vol=analyze(args[1],args[2],np.full(len(args[2]),10)).volumes.sum()
        for mode in ("weak_p1","cellwise_p0"):
            cfg={"divergence_mode":mode}
            for factor in (1e-7,1.,1e7):
                with self.subTest(mode=mode,factor=factor):
                    v=factor*args[1]
                    rec=dp.fixed_trace_flux_report(*args[:3],v,cfg)
                    self.assertFalse(rec["fixed_trace_compatible"])
                    self.assertAlmostEqual(rec["net_outward_flux"]/factor,3*vol,places=12)
                    expected=3*factor*np.cbrt(vol)/np.max(np.abs(v))
                    self.assertAlmostEqual(rec["normalized_signed_flux"],expected,places=12)
                    with patch.object(dp.p1,"build_projection",side_effect=AssertionError("no current projection")):
                        with self.assertRaises(dp.FixedTraceFluxError) as cm:
                            dp.project(*args,v,cfg)
                    self.assertAlmostEqual(cm.exception.report["normalized_signed_flux"],expected,places=12)
                    self.assertGreater(cm.exception.report["normalized_flux_lower_bound"],rec["constraint_tolerance"])
            good=dp.fixed_trace_flux_report(*args[:3],solenoidal(args[1]),cfg)
            self.assertTrue(good["fixed_trace_compatible"])
            self.assertLess(abs(good["normalized_signed_flux"]),1e-12)

    def test_tampered_velocity_and_multiplier(self):
        args = fixture()
        v = solenoidal(args[1])
        out, lam, _ = dp.project(*args, v)
        bad = out.copy()
        bad[4, 1] += .01
        with self.assertRaisesRegex(ValueError, "constraints"):
            dp.verify(*args, v, bad, lam)
        bad_lam = lam.copy()
        bad_lam[0] += .1
        with self.assertRaisesRegex(ValueError, "KKT"):
            dp.verify(*args, v, out, bad_lam)
        bad = out.copy()
        bad[0, 0] += .01
        with self.assertRaisesRegex(ValueError, "prescribed trace"):
            dp.verify(*args, v, bad, lam)

    def test_zero_field_and_work_cap(self):
        args = fixture()
        v = np.zeros_like(args[1])
        out, lam, report = dp.project(*args, v)
        np.testing.assert_array_equal(out, 0.)
        np.testing.assert_array_equal(lam, 0.)
        self.assertEqual(report["rms_cell_divergence"], 0.)
        with patch.object(dp, "_MAX_CONSTRAINTS", 1):
            with self.assertRaisesRegex(ValueError, "work cap"):
                dp.project(*args, v)
        for config in ({"divergence_mode": "anything"},
                       {"constraint_tolerance": True},
                       {"constraint_tolerance": 1e-3}):
            with self.assertRaises(ValueError):
                dp.settings(config)
