import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.diagnostics import dihedral_angles, hotspots, metric_quality
from eonmesh.quality import analyze
from eonmesh.surface import _directions

class DiagnosticsTests(unittest.TestCase):
    def test_regular_tet_and_stretched_target(self):
        p=np.array([[0.,0,0],[1.,0,0],[.5,np.sqrt(3)/2,0],[.5,np.sqrt(3)/6,np.sqrt(2/3)]])
        t=np.array([[0,1,2,3]])
        r=np.array([10])
        np.testing.assert_allclose(dihedral_angles(p,t),np.degrees(np.arccos(1/3)))
        stretch=p*np.array([2.,1.,1.])
        report=metric_quality(stretch,t,r,{"mode":"anisotropic","metric":[[.25,0,0],[0,1,0],[0,0,1]]},1.)
        self.assertAlmostEqual(report["10"]["metric_mean_ratio"]["min"],1)
        self.assertAlmostEqual(report["10"]["metric_edge_length"]["min"],1)
        self.assertLess(report["10"]["euclidean_mean_ratio"]["min"],1)
        # Convert mm^-2 and SI points; metric quality/length must not change.
        scaled=metric_quality(stretch*.001,t,r,{"mode":"anisotropic","metric":[[.25,0,0],[0,1,0],[0,0,1]]},.001)
        self.assertAlmostEqual(scaled["10"]["metric_mean_ratio"]["min"],1)

    def test_hotspots_and_locked_classification(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,.02]])
        t=np.array([[0,1,2,3]]); r=np.array([10])
        a=analyze(p,t,r)
        q=hotspots(p,t,r,np.full(len(a.faces),3),threshold=.5)
        self.assertEqual(q["regions"]["10"]["below_threshold"],1)
        self.assertEqual(q["regions"]["10"]["below_threshold_all_vertices_locked"],1)
        row=q["regions"]["10"]["worst_cells"][0]
        self.assertEqual(row["cell_id"],1)
        self.assertEqual(row["locked_nodes"],4)
        self.assertTrue(row["touches_exterior"])
        self.assertFalse(row["touches_interface"])
        self.assertEqual(row["incident_vertex_patch_tags"],[3])

    def test_angle_normals_invariant_to_coplanar_split(self):
        p=np.array([[0.,0,0],[2.,0,0],[0,2.,0],[0,0,1.],[1.,1.,0]])
        before=np.array([[0,1,2],[0,3,1]])
        after=np.array([[0,1,4],[0,4,2],[0,3,1]])
        q=_directions(p,before,np.array([0,1,2,3]),[],0,"angle")[0]
        v=_directions(p,after,np.arange(5),[],0,"angle")[0]
        np.testing.assert_allclose(q,v,atol=1e-15)
        with self.assertRaises(ValueError):
            _directions(p,before,np.arange(4),[],0,"bad")
