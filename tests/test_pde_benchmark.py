"""Benchmark reporting must not claim acceleration for incomparable work."""
import unittest

import numpy as np

from eonmesh.pde_benchmark import _coordinate_envelope, _summarize


def sample(rank, seconds, *, motion=.01, delta=0., steps=3, backend="a"*64,
           status="iteration_limit"):
    return {"ranks": rank, "seconds": seconds, "relative_motion": motion,
            "relative_difference": delta,
            "work": {"fluid": {"accepted_steps": steps, "status": status}},
            "receipt": {"backend_sha256": backend}}


class BenchmarkContract(unittest.TestCase):
    def test_comparable_medians(self):
        rows = [sample(1, 10), sample(2, 5), sample(2, 6), sample(1, 12)]
        report = _summarize(rows, [1, 2], 2, 1e-8, pairwise_spread=0.)
        self.assertTrue(report["comparable"])
        self.assertEqual(report["median_seconds"], {"1": 11, "2": 5.5})
        self.assertEqual(report["speedup"], {"1": 1., "2": 2.})

    def test_no_acceleration_for_noop(self):
        rows = [sample(1, 10, motion=0), sample(2, 5)]*2
        report = _summarize(rows, [1, 2], 2, 1e-8, pairwise_spread=0.)
        self.assertIsNone(report["speedup"])
        self.assertIn("no_resolved_mesh_motion", report["diagnostic_reasons"])

    def test_different_work_output_and_binary(self):
        rows = [sample(1, 10), sample(2, 5, delta=.1, steps=2, backend="b"*64)]*2
        report = _summarize(rows, [1, 2], 2, 1e-8, pairwise_spread=0.)
        self.assertFalse(report["comparable"])
        self.assertIsNone(report["speedup"])
        self.assertEqual(set(report["diagnostic_reasons"]),
                         {"different_coordinates", "different_work_counters_or_status",
                          "different_backend_identity"})

    def test_single_sample_is_diagnostic_only(self):
        report = _summarize([sample(1, 10), sample(2, 5)], [1, 2], 1, 1e-8,
                            pairwise_spread=0.)
        self.assertIsNone(report["speedup"])
        self.assertIn("fewer_than_two_samples", report["diagnostic_reasons"])


    def test_pairwise_envelope_detects_opposite_side_errors(self):
        reference = np.array([[0., 0., 0.], [1., 0., 0.]])
        lower, upper = reference.copy(), reference.copy()
        a, b = reference.copy(), reference.copy()
        a[0, 0] = 0.75e-8
        b[0, 0] = -0.75e-8
        self.assertAlmostEqual(_coordinate_envelope(lower, upper, a, 1.), 0.75e-8)
        spread = _coordinate_envelope(lower, upper, b, 1.)
        self.assertAlmostEqual(spread, 1.5e-8)
        rows = [sample(1, 10), sample(2, 5, delta=0.75e-8),
                sample(2, 5, delta=0.75e-8), sample(1, 10)]
        report = _summarize(rows, [1, 2], 2, 1e-8, pairwise_spread=spread)
        self.assertIsNone(report["speedup"])
        self.assertEqual(report["diagnostic_reasons"], ["different_coordinates"])
        self.assertEqual(report["max_pairwise_relative_difference"], spread)

    def test_quality_stalled_is_diagnostic_even_with_motion(self):
        rows = [sample(1, 10, status="quality_stalled"),
                sample(2, 5, status="quality_stalled")]*2
        report = _summarize(rows, [1, 2], 2, 1e-8, pairwise_spread=0.)
        self.assertIsNone(report["speedup"])
        self.assertEqual(report["diagnostic_reasons"], ["quality_stalled"])

    def test_single_rank_is_diagnostic(self):
        report = _summarize([sample(1, 10)]*2, [1], 2, 1e-8, pairwise_spread=0.)
        self.assertIsNone(report["speedup"])
        self.assertEqual(report["diagnostic_reasons"], ["no_parallel_comparison"])

    def test_incomplete_rank_matrix_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "rank samples"):
            _summarize([sample(1, 10)]*3 + [sample(2, 5)], [1, 2], 2,
                       1e-8, pairwise_spread=0.)

    def test_nonfinite_and_negative_diagnostics_are_rejected(self):
        for invalid in (float("nan"), float("inf"), -1.):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "coordinate diagnostic"):
                    _summarize([sample(1, 10), sample(2, 5, delta=invalid)]*2,
                               [1, 2], 2, 1e-8, pairwise_spread=0.)
                with self.assertRaisesRegex(ValueError, "pairwise coordinate spread"):
                    _summarize([sample(1, 10), sample(2, 5)]*2, [1, 2], 2,
                               1e-8, pairwise_spread=invalid)


if __name__ == "__main__":
    unittest.main()
