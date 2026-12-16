"""Geometry-only regression for bounded Tet10 reference subdivision."""
import unittest

import numpy as np

from eonmesh.tet10_quality import EDGE_ORDER, jacobian_audit
from eonmesh.tet10_subdivision import audit_recursive

CORNERS = np.eye(4)[:, 1:]
CELL = np.arange(10)[None]


def affine():
    return np.vstack((CORNERS, [(CORNERS[i]+CORNERS[j])/2 for i, j in EDGE_ORDER]))


def curved_valid():
    return np.vstack((CORNERS, [[.23704691447330117, -.17092194443794023, .04207657710177899],
        [.4545363510353153, .4498918175188927, .05400577503867705],
        [.11095966722638453, .39152235676694125, .007918563384420157],
        [.008332243567166383, .03378961745319469, .6013253163357726],
        [.7922070266798038, -.030722438310203153, .5336551440479235],
        [.14465153989393678, .48856446023190236, .5350422785785858]]))


def curved_invalid():
    return np.vstack((CORNERS, [[.6153631451472656, -.2234472818473107, -.29941420272409236],
        [.6260339854263125, .6945515824413225, .07223083125739384],
        [-.09928024449415568, .36372937521827836, -.24058651818064952],
        [.05830407078056474, .3149413592820129, .3968401040323016],
        [.48249071932188203, .01982655585804515, .6940572455480655],
        [-.04078545589300965, .6380231961898665, .5943822264645549]]))


def independent_det(points, barycentric):
    # Complex-step derivative of explicit nodal shape values, independent
    # of the production gradient and Bernstein interpolation routines.
    x = np.asarray(points, dtype=float)-points[0]
    x /= np.max(np.abs(x))
    u = np.asarray(barycentric)[1:].astype(complex)
    def mapping(z):
        l = np.r_[1-z.sum(), z]
        values = np.r_[l*(2*l-1), 4*l[0]*l[1], 4*l[1]*l[2], 4*l[2]*l[0],
                       4*l[0]*l[3], 4*l[1]*l[3], 4*l[2]*l[3]]
        return values@x
    jac = np.column_stack([mapping(u+1e-24j*e).imag/1e-24 for e in np.eye(3)])
    return float(np.linalg.det(jac))


class Tet10SubdivisionTests(unittest.TestCase):
    def test_root_acceptance_is_unchanged(self):
        p = affine()
        a = audit_recursive(p, CELL)
        self.assertTrue(a['all_positive'])
        self.assertEqual(a['total_subcells_evaluated'], 0)
        np.testing.assert_allclose(a['lower_bound_scaled'], [1.], atol=1e-13)
        p[4] = [-.5, 0., 0.]
        b = audit_recursive(p, CELL)
        self.assertEqual(b['sampled_nonpositive'], 1)
        self.assertEqual(b['total_subcells_evaluated'], 0)

    def test_positive_curved_cell_recovers_from_inconclusive_root(self):
        p = curved_valid()
        copy = p.copy()
        root = jacobian_audit(p, CELL)
        self.assertEqual(root['unresolved'], 1)
        a = audit_recursive(p, CELL)
        self.assertTrue(a['all_positive'])
        self.assertEqual(a['refined_positive'], 1)
        self.assertGreater(a['lower_bound_scaled'][0], .1)
        samples = np.random.default_rng(21).dirichlet(np.ones(4), size=256)
        lower = a['lower_bound_scaled'][0]
        self.assertTrue(all(independent_det(p, v) >= lower-1e-12 for v in samples))
        np.testing.assert_array_equal(p, copy)
        self.assertFalse(a['exact_arithmetic_certificate'])

    def test_hidden_inversion_witness(self):
        p = curved_invalid()
        root = jacobian_audit(p, CELL)
        self.assertEqual(root['unresolved'], 1)
        self.assertGreater(root['min_sampled_scaled'][0], 0.)
        a = audit_recursive(p, CELL)
        self.assertEqual(a['refined_nonpositive'], 1)
        self.assertFalse(a['all_positive'])
        witness = a['new_nonpositive_witnesses'][0]
        l = np.asarray(witness['barycentric'])
        self.assertTrue(np.all(l >= 0))
        self.assertAlmostEqual(float(l.sum()), 1., places=14)
        self.assertLess(independent_det(p, l), 0.)
        self.assertAlmostEqual(independent_det(p, l), witness['determinant_scaled'], places=13)

    def test_budgets_never_accept_partial_partition(self):
        p = curved_valid()
        for options, reason in (({'max_depth': 0}, 'depth'),
                                ({'max_depth': 1}, 'depth'),
                                ({'max_subcells': 1}, 'cell_budget'),
                                ({'max_total_subcells': 0}, 'total_budget')):
            with self.subTest(options=options):
                a = audit_recursive(p, CELL, **options)
                self.assertEqual(a['unresolved'], 1)
                self.assertEqual(a['unresolved_reasons'][reason], 1)
                self.assertFalse(a['all_positive'])
        # Budget is shared across cells, and the second cell cannot use
        # work reserved for the first one or inherit its result.
        x = np.vstack((p, p+[3., 0., 0.]))
        a = audit_recursive(x, np.vstack((CELL, CELL+10)), max_total_subcells=4)
        np.testing.assert_array_equal(a['status'], [1, 0])
        self.assertEqual(a['total_subcells_evaluated'], 4)
        self.assertEqual(a['unresolved_reasons']['total_budget'], 1)

    def test_scale_invariance_and_invalid_controls(self):
        for p in (curved_valid(), curved_invalid()):
            a = audit_recursive(p, CELL)
            for scale in (1e-90, 1e90):
                b = audit_recursive(p*scale, CELL)
                np.testing.assert_array_equal(b['status'], a['status'])
                np.testing.assert_allclose(b['lower_bound_scaled'], a['lower_bound_scaled'], atol=1e-13)
                np.testing.assert_allclose(b['min_sampled_scaled'], a['min_sampled_scaled'], atol=1e-13)
        for options in ({'max_depth': True}, {'max_depth': 25},
                        {'max_subcells': -1}, {'max_total_subcells': 1000001}):
            with self.assertRaises(ValueError):
                audit_recursive(affine(), CELL, **options)


if __name__ == '__main__':
    unittest.main()
