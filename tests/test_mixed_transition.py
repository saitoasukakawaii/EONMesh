"""A pyramid connects one prism side to a tetrahedral face."""
import unittest

import numpy as np

from eonmesh.mixed_transition import audit_transition


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.],
                           [0.,0.,1.], [1.,0.,1.], [0.,1.,1.],
                           [.5,-1.,.5], [.5,-.5,-.5]])
        self.cells = dict(tets=[[0,1,6,7]], wedges=[[0,1,2,3,4,5]],
                          pyramids=[[0,1,4,3,6]])

    def test_transition(self):
        r = audit_transition(self.p, **self.cells)
        np.testing.assert_allclose(r["volumes"], [1/8, 1/2, 1/3])
        self.assertEqual(len(r["minima"]), 3)
        self.assertTrue(all(v > 0 for v in r["minima"].values()))
        shared = {(a,b): f for f,a,b in r["faces"] if b >= 0}
        self.assertEqual(shared, {(0,2): (0,6,1), (1,2): (0,1,4,3)})
        self.assertEqual(sum(b < 0 for _,_,b in r["faces"]), 10)

    def test_rotation_renumbering_and_units(self):
        perm = np.array([7,1,4,0,2,3,5,6])
        cells = dict(self.cells, pyramids=[[4,3,0,1,6]])
        ids = {k: np.argsort(perm)[v] for k,v in cells.items()}
        r = audit_transition(self.p[perm]*.001, **ids)
        np.testing.assert_allclose(r["volumes"]*1e9, [1/8, 1/2, 1/3])

    def test_reject_split_quad_even_when_both_halves_are_present(self):
        with self.assertRaisesRegex(ValueError, "quadrilateral"):
            audit_transition(self.p, wedges=self.cells["wedges"],
                             tets=[[0,1,4,6],[0,4,3,6]])

    def test_reject_inverted_cells(self):
        for key, row in self.cells.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = row[0].copy()
                bad[0], bad[1] = bad[1], bad[0]
                audit_transition(self.p, **{key: [bad]})

    def test_same_side_and_three_owners(self):
        w = self.cells["wedges"]
        y = self.cells["pyramids"]
        with self.assertRaisesRegex(ValueError, "orientation"):
            audit_transition(self.p, wedges=w+w)
        with self.assertRaisesRegex(ValueError, "nonmanifold mixed face"):
            audit_transition(self.p, wedges=w, pyramids=y+y)

    def test_detached_and_pinched_cells(self):
        p = np.vstack((self.p, self.p + 4))
        with self.assertRaisesRegex(ValueError, "face-connected"):
            audit_transition(p, tets=[[0,1,6,7],[8,9,14,15]])
        with self.assertRaisesRegex(ValueError, "exterior edge"):
            audit_transition(self.p, wedges=self.cells["wedges"], tets=self.cells["tets"])

    def test_invalid_connectivity(self):
        for bad in ([[0,1,2,-1]], [[0,1,2,8]], [[0,1,2,2]], [[0.,1.,2.,3.]], None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit_transition(self.p, tets=bad)
