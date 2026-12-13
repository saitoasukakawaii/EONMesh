"""Benchmark reporting must not claim acceleration for incomparable work."""
import unittest

from eonmesh.pde_benchmark import _summarize


def sample(rank, seconds, *, motion=.01, delta=0., steps=3, backend="a"*64):
    return {"ranks": rank, "seconds": seconds, "relative_motion": motion,
            "relative_difference": delta, "work": {"fluid": {"accepted_steps": steps}},
            "receipt": {"backend_sha256": backend}}


class BenchmarkContract(unittest.TestCase):
    def test_comparable_medians(self):
        rows = [sample(1, 10), sample(2, 5), sample(2, 6), sample(1, 12)]
        report = _summarize(rows, [1, 2], 2, 1e-8)
        self.assertTrue(report["comparable"])
        self.assertEqual(report["median_seconds"], {"1": 11, "2": 5.5})
        self.assertEqual(report["speedup"], {"1": 1., "2": 2.})

    def test_no_acceleration_for_noop(self):
        rows = [sample(1, 10, motion=0), sample(2, 5)]*2
        report = _summarize(rows, [1, 2], 2, 1e-8)
        self.assertIsNone(report["speedup"])
        self.assertIn("no_resolved_mesh_motion", report["diagnostic_reasons"])

    def test_different_work_output_and_binary(self):
        rows = [sample(1, 10), sample(2, 5, delta=.1, steps=2, backend="b"*64)]*2
        report = _summarize(rows, [1, 2], 2, 1e-8)
        self.assertFalse(report["comparable"])
        self.assertIsNone(report["speedup"])
        self.assertEqual(set(report["diagnostic_reasons"]),
                         {"different_coordinates", "different_work_counters_or_status",
                          "different_backend_identity"})

    def test_single_sample_is_diagnostic_only(self):
        report = _summarize([sample(1, 10), sample(2, 5)], [1, 2], 1, 1e-8)
        self.assertIsNone(report["speedup"])
        self.assertIn("fewer_than_two_samples", report["diagnostic_reasons"])


if __name__ == "__main__":
    unittest.main()
