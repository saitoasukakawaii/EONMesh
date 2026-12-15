"""Independent references for the optional native mesh operations."""
from importlib.util import find_spec
import unittest

import numpy as np

from eonmesh import native
from eonmesh.quality import analyze
from tests.benchmark_large_mesh import grid


@unittest.skipUnless(find_spec("_eonmesh"), "native wheel optional")
class NativeGeometry(unittest.TestCase):
    def test_layers(self):
        from eonmesh.layer_columns import audit_columns
        from eonmesh.mixed_transition import audit_transition
        base = np.array([[0.,0,0], [1,0,0], [1,1,0], [0,1,0]])
        f = np.array([[0,1,2], [0,2,3]])
        d = np.array([[0,0,-v] for v in (1.,1.,2.,2.)])
        p, w = native.extrude(base, f, d, layers=5, growth=1.4)
        audit_columns(p, w, layers=5, growth=1.4, thickness=[1,1,2,2])
        a = audit_transition(p, wedges=w)
        b = audit_transition(p, wedges=w, backend="native")
        self.assertEqual(a["faces"], b["faces"])
        np.testing.assert_allclose(a["volumes"], b["volumes"])
        self.assertAlmostEqual(b["volumes"].sum(), 1.5)
        with self.assertRaises(ValueError):
            native.extrude(base, f, -d, layers=2)

    def test_mixed(self):
        from eonmesh.mixed_transition import audit_transition
        p = np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1],
                      [.5,-1,.5],[.5,-.5,-.5]])
        args = dict(tets=[[0,1,6,7]], wedges=[[0,1,2,3,4,5]], pyramids=[[0,1,4,3,6]])
        a = audit_transition(p, **args)
        b = audit_transition(p, **args, backend="native")
        self.assertEqual(a["faces"], b["faces"])
        np.testing.assert_allclose(a["volumes"], b["volumes"])
        for key in a["minima"]:
            self.assertAlmostEqual(a["minima"][key], b["minima"][key])
        for bad in (dict(wedges=args["wedges"]*2),
                    dict(wedges=args["wedges"], tets=[[0,1,4,6],[0,4,3,6]]),
                    dict(pyramids=[[0,3,4,1,6]])):
            with self.assertRaises(ValueError):
                audit_transition(p, backend="native", **bad)

    def test_tet10(self):
        from eonmesh.tet10_quality import jacobian_audit, EDGE_ORDER
        from tests.test_tet10_subdivision import affine, curved_valid, curved_invalid, CELL
        from eonmesh.tet10_subdivision import audit_recursive
        for example in (curved_valid(), curved_invalid()):
            ref = audit_recursive(example, CELL)
            actual = audit_recursive(example, CELL, backend="native")
            np.testing.assert_array_equal(ref["status"], actual["status"])
        p, t = grid(3)
        q, cells = native.elevate(p, t, np.ones(len(t), int))
        ids = {}
        for row in cells:
            for k, (u, v) in enumerate(EDGE_ORDER):
                key = tuple(sorted((row[u], row[v])))
                self.assertEqual(ids.setdefault(key, row[4+k]), row[4+k])
        self.assertEqual(len(q), len(p)+len(ids))
        self.assertTrue(jacobian_audit(q, cells)["all_positive"])
        bad = affine()
        bad[4] = [-.5, 0, 0]
        for x in (affine(), curved_valid(), curved_invalid(), bad):
            a = jacobian_audit(x, CELL)
            b = jacobian_audit(x, CELL, backend="native")
            for k in a:
                np.testing.assert_allclose(a[k], b[k], atol=1e-13)
