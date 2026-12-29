"""Independent face quadrature, sign conventions, and non-cancelling errors."""

import unittest
from dataclasses import replace

import numpy as np

from eonmesh.quality import analyze
from eonmesh.swept_volume import _integrate, remesh_jump, segment_balance


class SweptVolumeTests(unittest.TestCase):
    def setUp(self):
        self.p = np.vstack((np.eye(4)[:, 1:], [0, 0, -1]))
        self.t = np.array([[0, 2, 1, 4], [0, 1, 2, 3]])
        self.r = np.array([10, 20])
        self.a = analyze(self.p, self.t, self.r)
        self.codes = np.where(self.r[self.a.owners] == 10, 1, 14)
        self.codes[self.a.neighbors >= 0] = 3

    def test_affine_motion_matches_gauss_rule_and_reversal(self):
        rng = np.random.default_rng(8823)
        x, y = rng.normal(size=(2, 3000, 3))
        f = np.arange(len(x)).reshape(-1, 3)
        result, _ = _integrate(x, y, f)
        reference = np.zeros(len(f))
        d = (y - x)[f].mean(axis=1)
        for t in (0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6):
            a, b, c = ((1 - t) * x + t * y)[f.T]
            reference += np.einsum("ij,ij->i", d, np.cross(b - a, c - a)) / 4
        np.testing.assert_allclose(result, reference, rtol=2e-14, atol=2e-15)
        np.testing.assert_allclose(_integrate(y, x, f)[0], -result, atol=1e-14)

    def test_shared_wall_opposite_signs_and_subdivision_additivity(self):
        def balance(x, y):
            return segment_balance(
                x,
                y,
                self.t,
                analyze(x, self.t, self.r).volumes,
                analyze(y, self.t, self.r),
                self.r,
                self.codes,
            )

        q = self.p.copy()
        q[:3, 2] += 0.23
        m = 0.7 * self.p + 0.3 * q
        full, one, two = balance(self.p, q), balance(self.p, m), balance(m, q)
        wall = full["groups"]["10"]["patches_m3"]["3"]
        self.assertAlmostEqual(wall, 0.115)
        self.assertEqual(wall, -full["groups"]["20"]["patches_m3"]["13"])
        self.assertLess(full["max_scaled_cell_error"], 1e-14)
        for k, row in full["groups"].items():
            self.assertAlmostEqual(row["end_m3"] - row["start_m3"], row["outward_swept_m3"])
            self.assertAlmostEqual(
                row["outward_swept_m3"],
                one["groups"][k]["outward_swept_m3"] + two["groups"][k]["outward_swept_m3"],
            )
            self.assertLess(row["scaled_error"], 1e-14)

    def test_boundary_orientation_error_independent_of_cell_volume(self):
        q = self.p + [0, 0, 1e4]
        b = analyze(q, self.t, self.r)
        check = segment_balance(self.p, q, self.t, self.a.volumes, b, self.r)
        for v in check["groups"].values():
            self.assertEqual(v["outward_swept_m3"], 0)
        f = b.faces.copy()
        f[b.neighbors >= 0] = f[b.neighbors >= 0, ::-1]
        with self.assertRaisesRegex(ValueError, "boundary volume mismatch"):
            segment_balance(self.p, q, self.t, self.a.volumes, replace(b, faces=f), self.r)
        with self.assertRaisesRegex(ValueError, "volume mismatch for cell"):
            segment_balance(self.p, q, self.t, self.a.volumes * 0.9, b, self.r)

    def test_instant_remesh_cannot_cancel_between_channels(self):
        before = np.array([1e-22, 2e-22, 3e-6])
        groups = np.array([1, 2, 0])
        after = np.array([1e-22, 1e-22, 3e-6, 1e-22])
        new = np.array([2, 1, 0, 2])
        self.assertEqual(remesh_jump(before, groups, after, new), {"1": 0, "2": 0, "0": 0})
        after[0] += 1e-25
        after[1] -= 1e-25
        with self.assertRaisesRegex(ValueError, "volume of group"):
            remesh_jump(before, groups, after, new)
        with self.assertRaisesRegex(ValueError, "group changed"):
            remesh_jump(before, groups, after, new + 1)
