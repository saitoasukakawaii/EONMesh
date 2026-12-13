import unittest
from unittest.mock import patch
import numpy as np
from eonmesh.quality import _metrics, _metrics_block


class ChunkMetricTests(unittest.TestCase):
    def test_equivalence_and_invalid_late_block(self):
        p = np.array([[0.,0,0],[1.,0,0],[0.,1,0],[0.,0,1.]])
        pts = np.vstack([p + [2*i, 0, 0] for i in range(5)])
        cells = np.arange(20).reshape(-1, 4)
        a, b = _metrics_block(pts, cells)
        with patch("eonmesh.quality._METRIC_BLOCK", 2):
            q, r = _metrics(pts, cells)
            np.testing.assert_array_equal(q, a)
            np.testing.assert_array_equal(r, b)
            cells[-1, [0,1]] = cells[-1, [1,0]]
            with self.assertRaisesRegex(ValueError, "block starting at 4"):
                _metrics(pts, cells)
