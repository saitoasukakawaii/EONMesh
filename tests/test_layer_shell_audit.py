"""CORE-06F: independently reconstruct actual swept shell incidence and fill."""
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from eonmesh.layer_columns import reconstruct_columns
from eonmesh.layer_shell_audit import audit_fill, audit_shells


def fixture():
    p = np.array([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.],
                  [0.,0.,.5],[1.,0.,.5],[0.,1.,.5],
                  [0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    w = np.array([[0,1,2,3,4,5],[3,4,5,6,7,8]])
    wall = np.array([[6,7,8]])
    # The side triangles meet the intermediate shell at their existing
    # vertices; the core-side cap is intentionally excluded from the
    # input of this shell-only API (it is part of the fluid interior).
    return p, w, wall


class LayerShellAuditTests(unittest.TestCase):
    def test_all_internal_shells_and_outer_boundary_checked_once(self):
        p, w, wall = fixture()
        with patch("eonmesh.layer_shell_audit.check_intersections") as check:
            info = audit_shells(p, w, wall, wall, layers=2)
            check.assert_called_once()
            np.testing.assert_array_equal(check.call_args.args[1],
                                          [[3,4,5],[0,1,2],[6,7,8]])
        self.assertEqual(info["checked_triangles"], 3)
        self.assertEqual(info["layer_shells"], 2)
        self.assertTrue(info["actual_wedge_faces_verified"])
        self.assertFalse(info["global_volume_intersection_certificate"])

    def test_valid_columns_do_not_imply_correct_wedge_shell_incidence(self):
        p, w, wall = fixture()
        p = np.vstack((p,p+[4.,0.,0.]))
        w = np.vstack((w,w+9))
        wall = np.vstack((wall,wall+9))
        original = reconstruct_columns(w, len(p), 2)
        # Exchange one complete vertical edge between the two inner
        # wedges. All column chains are unchanged, but actual wedge
        # triangles no longer agree with the original wall triangles.
        w[0,[2,5]], w[2,[2,5]] = w[2,[2,5]].copy(), w[0,[2,5]].copy()
        np.testing.assert_array_equal(reconstruct_columns(w,len(p),2),original)
        with patch("eonmesh.layer_shell_audit.check_intersections") as check:
            with self.assertRaisesRegex(ValueError, "triangle incidence"):
                audit_shells(p,w,wall,wall,layers=2)
            check.assert_not_called()

    def test_fill_and_tagged_area_independent_of_units(self):
        p = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        f = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        t = np.array([1,2,3,3])
        for scale in (1.,.001,1000.):
            v = np.array([scale**3/6])
            info = audit_fill(p*scale,f,t,p*scale,f,t,v)
            self.assertTrue(info["original_fill_verified"])
            self.assertAlmostEqual(info["relative_fluid_volume_error"],0.)
            self.assertEqual(set(info["relative_tagged_area_errors"]),{"1","2","3"})
        with self.assertRaisesRegex(ValueError,"lumen volume"):
            audit_fill(p,f,t,p,f,t,[.15])
        with self.assertRaisesRegex(ValueError,"tagged boundary area"):
            audit_fill(p,f,t,p*1.1,f,t,[1/6])
        with self.assertRaisesRegex(ValueError,"physical tags"):
            audit_fill(p,f,t,p,f,np.array([1,2,3,4]),[1/6])

    def test_fill_rejects_missing_flipped_and_overused_edges(self):
        p = np.vstack((np.zeros(3), np.eye(3)))
        f = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        flipped = f.copy()
        flipped[-1] = flipped[-1, ::-1]
        for bad in (f[:-1], flipped, np.vstack((f, f))):
            for source, boundary in ((bad, bad), (f, bad)):
                with self.subTest(source=source, boundary=boundary):
                    with self.assertRaisesRegex(ValueError, "source surface|fluid boundary"):
                        audit_fill(p, source, [1]*len(source), p, boundary,
                                   [1]*len(boundary), [1/6])

    def test_fill_detects_equal_area_tag_exchange_and_translation(self):
        p = np.vstack((np.zeros(3), np.eye(3)))
        f = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        t = [1,2,3,3]
        for q, tags in ((p, [1,3,2,3]), (p + .01, t)):
            with self.assertRaisesRegex(ValueError, "tagged boundary centroid"):
                audit_fill(p, f, t, q, f, tags, [1/6])

    def test_fill_accepts_unequal_area_subdivision(self):
        p = np.vstack((np.zeros(3), np.eye(3)))
        f = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        q = np.vstack((p, [.2,.3,0.]))
        g = np.vstack((f[:-1], [0,2,4], [2,1,4], [1,0,4]))
        for scale in (.001, 1000.):
            info = audit_fill(5+p*scale, f, [1,2,3,4], 5+q*scale, g,
                              [1,2,3,4,4,4], [scale**3/6])
            self.assertTrue(info["original_fill_verified"])

    def test_invalid_shell_identity_rejected_before_collision_query(self):
        p,w,wall = fixture()
        for boundary in (np.array([[0,1,2]]),np.vstack((wall,wall))):
            with self.subTest(boundary=boundary), patch(
                    "eonmesh.layer_shell_audit.check_intersections") as check:
                with self.assertRaises(ValueError):
                    audit_shells(p,w,wall,boundary,layers=2)
                check.assert_not_called()

    @unittest.skipUnless(find_spec("igl"),"requires actual CGAL collision backend")
    def test_real_cgal_detects_contact_of_intermediate_shells(self):
        p,w,wall = fixture()
        # Distinct wall columns are disjoint at their ends but two
        # intermediate shell triangles coincide with distinct node IDs.
        other = p.copy()
        other[:3,2] = -1.
        other[3:6,2] = .5
        other[6:,2] = 2.
        xyz = np.vstack((p,other))
        wedges = np.vstack((w,w+9))
        walls = np.vstack((wall,wall+9))
        with self.assertRaisesRegex(ValueError,"feedback swept layer shells: .*triangles"):
            audit_shells(xyz,wedges,walls,walls,layers=2)


if __name__ == "__main__":
    unittest.main()
