import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.quality import _OUTWARD, _group_rows, _tet_face_order, _face_vertices, _boundary
from eonmesh.partition import _adjacency
from eonmesh.topology import audit_domains
from eonmesh.domains import split
from eonmesh.quality import analyze
from tests.benchmark_large_mesh import grid


class PackedFacesTests(unittest.TestCase):
    def test_exact_order_pairing_and_fallback(self):
        rng=np.random.default_rng(42)
        for dtype in (np.int32,np.int64):
            cells=np.array([rng.choice(50,4,replace=False) for _ in range(150)],dtype=dtype)
            # Force equal faces and ties at block boundaries.
            cells[17]=cells[0,[1,0,2,3]]
            cells[80]=cells[0]
            for offset in (0,2**21):
                t=cells.astype(np.int64)+offset
                raw=t[:,_OUTWARD].reshape(-1,3)
                expected=_group_rows(np.sort(raw,axis=1))
                with patch("eonmesh.quality._FACE_BLOCK",7):
                    actual=_tet_face_order(t)
                np.testing.assert_array_equal(actual[0],expected[0])
                np.testing.assert_array_equal(actual[1],expected[1])
                np.testing.assert_array_equal(_face_vertices(t,actual[0]),raw[expected[0]])
                left,right=_adjacency(t)
                np.testing.assert_array_equal(left,expected[0][:-1][expected[1]]//4)
                np.testing.assert_array_equal(right,expected[0][1:][expected[1]]//4)

    def test_boundary_exactness_and_invalid_faces(self):
        p,t=grid(3)
        r=np.where(p[t].mean(axis=1)[:,0]<.5,10,20)
        original=analyze(p,t,r)
        with patch("eonmesh.quality._FACE_MAX",0):
            fallback=analyze(p,t,r)
        for name in ("faces","owners","neighbors","volumes","mean_ratio"):
            np.testing.assert_array_equal(getattr(original,name),getattr(fallback,name))
        self.assertEqual(original.report,fallback.report)
        t=np.array([[0,1,2,3],[0,1,2,4]])
        with self.assertRaisesRegex(ValueError,"orientation"):
            _boundary(t,np.ones(2,dtype=int))
        t=np.vstack((t,[0,1,2,5]))
        with self.assertRaisesRegex(ValueError,"non-manifold"):
            _boundary(t,np.ones(3,dtype=int))
