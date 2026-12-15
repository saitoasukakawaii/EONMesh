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


@unittest.skipUnless(find_spec("_eonmesh"), "native wheel optional")
class NativeAdapt(unittest.TestCase):
    def test_metric(self):
        from eonmesh.metric_gradation import smooth, MetricGradationError
        m = np.array([np.eye(3), np.diag([3.,1,2]), [[2,.2,0],[.2,2,0],[0,0,1]]])
        e = np.array([[1,0],[0,1],[1,2]])
        ref, _ = smooth(m, e, fixed_nodes=[0])
        got, report = smooth(m, e, fixed_nodes=[0], backend="native")
        np.testing.assert_allclose(ref, got, atol=1e-12)
        np.testing.assert_array_equal(m[0], got[0])
        self.assertGreater(report["iterations"], 0)
        with self.assertRaises(MetricGradationError):
            smooth(m, e, fixed_nodes=[0,1], backend="native")
        with self.assertRaises(MetricGradationError):
            smooth(m, e, max_log_change=.01, backend="native")
        p = np.eye(3)
        delta = p[e[:,0]]-p[e[:,1]]
        mean = m[e].mean(axis=1)
        ref = np.sqrt(np.einsum("ij,ijk,ik->i", delta, mean, delta))
        np.testing.assert_allclose(native.metric_lengths(p, m, e), ref)
        m[0,0,0] = -1
        with self.assertRaises(ValueError):
            native.metric_lengths(p, m, e)

    def test_adapt(self):
        from eonmesh.conservative_transfer import nested_geometry
        p, t = grid(4)
        r = np.where(p[t, 0].mean(axis=1) < .5, 10, 20)
        m = np.broadcast_to(np.diag([20.,25.,30.]), (len(p), 3, 3))
        old = analyze(p, t, r)
        for policy in ("interior", "interface", "both"):
            q = native.refine_metric(p, t, r, m, max_edges=7, edge_policy=policy)
            self.assertEqual(len(q["edges"]), 7)
            self.assertTrue((np.diff(q["lengths"]) <= 0).all())
            v, w = nested_geometry(p, t, r, q["points"], q["cells"], q["regions"], q["parent"])
            self.assertAlmostEqual(v.sum(), w.sum())
            new = analyze(q["points"], q["cells"], q["regions"])
            np.testing.assert_array_equal(old.faces[old.neighbors < 0], new.faces[new.neighbors < 0])
            mids = set(range(len(p), len(q["points"])))
            shared = set(new.faces[new.neighbors >= 0].ravel())
            if policy == "interface":
                self.assertTrue(mids <= shared)
            if policy == "interior":
                self.assertFalse(mids & shared)
        q = native.refine_metric(p, t, r, m, min_quality=1.)
        np.testing.assert_array_equal(t, q["cells"])
        self.assertGreater(q["rejected"], 0)
        with self.assertRaises(ValueError):
            native.refine_metric(p, t, r, m, marked=[1,1])

    def test_optimization(self):
        from eonmesh.repair import relocate
        p, t = grid(2)
        p[13] += [.28, -.04, .01]
        r = np.full(len(t), 10)
        cfg = dict(target=.9, passes=2)
        ref, _, _ = relocate(p, t, r, None, cfg)
        x, a, report = relocate(p, t, r, None, cfg, backend="native")
        np.testing.assert_allclose(ref, x, atol=1e-13)
        self.assertGreater(a.mean_ratio.min(), analyze(p, t, r).mean_ratio.min())
        self.assertGreater(report["accepted_moves"], 0)
        tags = r.copy()
        tags[0] = 20
        fixed, _, _ = relocate(p, t, r, tags, cfg, backend="native")
        np.testing.assert_array_equal(fixed, p)
