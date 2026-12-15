"""CORE-07C: local conversion and preservation of exposed faces."""
import unittest

import numpy as np

from eonmesh.pyramid_transition import build_transitions


class PyramidTransitionTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.],
                           [0.,0.,1.], [1.,0.,1.], [0.,1.,1.],
                           [.5,-1.,.5], [.5,-.5,-.5], [1.,1.,.5]])
        self.w = np.array([[0,1,2,3,4,5]])
        self.t = np.array([[0,1,4,6], [0,1,6,7], [0,4,3,6]])

    def test_both_diagonals_preserve_boundary_and_material(self):
        expected = {(0,1,2), (3,4,5), (1,2,4,5), (0,2,3,5),
                    (1,4,6), (3,4,6), (0,3,6), (1,6,7), (0,6,7), (0,1,7)}
        for t in (self.t, [[1,4,3,6], [0,1,6,7], [1,3,0,6]]):
            r = build_transitions(self.p, tets=t, wedges=self.w, tet_regions=[10,20,10])
            np.testing.assert_array_equal(r["pyramid_sources"], [[0,2]])
            np.testing.assert_array_equal(r["retained_tet_ids"], [1])
            np.testing.assert_array_equal(r["pyramids"], [[0,1,4,3,6]])
            np.testing.assert_array_equal(r["tet_regions"], [20])
            np.testing.assert_array_equal(r["pyramid_regions"], [10])
            np.testing.assert_allclose(r["audit"]["volumes"], [1/8,1/2,1/3])
            actual = {tuple(sorted(f)) for f,_,n in r["audit"]["faces"] if n == -1}
            self.assertEqual(actual, expected)

    def test_two_sides_and_empty_tet_block(self):
        t = [[0,1,4,6], [0,4,3,6], [1,2,5,8], [1,5,4,8]]
        r = build_transitions(self.p, tets=t, wedges=self.w)
        self.assertEqual(r["tets"].shape, (0,4))
        np.testing.assert_array_equal(r["pyramid_sources"], [[0,1],[2,3]])
        np.testing.assert_allclose(r["audit"]["volumes"], [1/2,1/3,1/3])

    def test_no_split_keeps_conforming_tet(self):
        p = np.vstack((self.p, [0.,0.,2.]))
        t = [[3,4,5,9]]
        r = build_transitions(p, tets=t, wedges=self.w, tet_regions=[42])
        np.testing.assert_array_equal(r["tets"], t)
        self.assertEqual(r["pyramids"].shape, (0,5))
        self.assertEqual(r["pyramid_regions"].shape, (0,))

    def test_renumbered_and_scaled(self):
        perm = np.array([8,5,4,3,1,7,2,0,6])
        ids = np.argsort(perm)
        for scale in (.001, 1000.):
            r = build_transitions(self.p[perm]*scale, tets=ids[self.t[::-1]],
                                  wedges=ids[self.w])
            np.testing.assert_allclose(r["audit"]["volumes"]/scale**3, [1/8,1/2,1/3])

    def test_reject_warp_and_cross_material(self):
        p = self.p.copy()
        p[4,1] += .01
        with self.assertRaisesRegex(ValueError, "planar"):
            build_transitions(p, tets=self.t, wedges=self.w)
        with self.assertRaisesRegex(ValueError, "material"):
            build_transitions(self.p, tets=self.t, wedges=self.w, tet_regions=[1,1,2])

    def test_reject_ambiguous_incomplete_and_different_apex(self):
        for t, message in ((self.t[:1], "incomplete"),
                           (self.t[[0,0,2]], "ambiguous"),
                           ([[0,1,4,6],[0,4,3,7]], "common apex")):
            with self.subTest(t=t), self.assertRaisesRegex(ValueError, message):
                build_transitions(self.p, tets=t, wedges=self.w)

    def test_second_invalid_candidate_leaves_inputs_untouched(self):
        t = np.array([[0,1,4,6], [0,4,3,6], [1,2,5,8]])
        original = [a.copy() for a in (self.p, t, self.w)]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            build_transitions(self.p, tets=t, wedges=self.w)
        for a, b in zip(original, (self.p, t, self.w)):
            np.testing.assert_array_equal(a, b)
