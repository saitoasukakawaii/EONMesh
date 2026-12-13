import unittest
from importlib.util import find_spec
import numpy as np
from eonmesh.surface_size import refine,targets
from eonmesh.surface import normals
from eonmesh.topology import _surface
from eonmesh.metric import field
from eonmesh.centerline import Lines


class SurfaceMetricTests(unittest.TestCase):
    def test_refinement_preserves_faces_and_labels(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])
        f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        tags=np.array([1,2,3,3])
        cfg={"min_size":.18,"max_size":.5,"max_faces":10000}
        q,g,t,h=refine(p,f,tags,cfg)
        self.assertGreater(len(g),len(f))
        a=_surface(g)
        self.assertEqual(a["open_edges"],0)
        self.assertEqual(a["orientation_conflicts"],0)
        for tag in set(tags):
            self.assertAlmostEqual(np.linalg.norm(normals(p,f[tags==tag]),axis=1).sum(),
                                   np.linalg.norm(normals(q,g[t==tag]),axis=1).sum())
        for i,j in ((0,1),(1,2),(2,0)):
            self.assertTrue(np.all(np.linalg.norm(q[g[:,i]]-q[g[:,j]],axis=1)<=
                                    np.minimum(h[g[:,i]],h[g[:,j]])*(1+1e-12)))
        with self.assertRaisesRegex(ValueError,"budget"):
            refine(p,f,tags,{**cfg,"max_faces":4})

    @unittest.skipUnless(find_spec("scipy"),"requires SciPy")
    def test_smooth_tensor_at_curved_branch(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])
        e=np.array([[0,1],[0,2],[0,3]])
        lines=Lines(p,e,np.array([2,100,101]),np.ones(4),np.ones(4))
        x=np.array([[.25,.25,.25],[.250001,.25,.25]])
        cfg={"mode":"anisotropic-centerline","axial_ratio":2,"metric_radius":.4}
        m=field(x,cfg,1.,lines)
        np.testing.assert_allclose(m[0],.75*np.eye(3),atol=1e-13)
        self.assertLess(np.max(abs(m[1]-m[0])),1e-5)
        self.assertGreater(np.linalg.eigvalsh(m).min(),0)
        with self.assertRaisesRegex(ValueError,"mutually exclusive"):
            field(x,{**cfg,"metric_neighbors":2},1.,lines)
