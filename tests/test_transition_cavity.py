"""CORE-07D different-apex bridge reconstruction and VTU exchange."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.pyramid_transition import build_transitions
from eonmesh.transition_vtu import write_transition_vtu


class CavityTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0.,0.,0.],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1],
                           [.8,-1,.2],[.2,-1,.8]])
        self.t = np.array([[0,1,4,6],[0,4,3,7],[0,4,7,6]])
        self.w = [[0,1,2,3,4,5]]

    def build(self):
        return build_transitions(self.p, tets=self.t, wedges=self.w,
                                 tet_regions=[10,10,10], rebuild=True)

    def test_boundary_volume_and_provenance(self):
        r = self.build()
        np.testing.assert_array_equal(r["points"][:8], self.p)
        np.testing.assert_allclose(r["points"][8], [.5,-1/3,.5])
        np.testing.assert_array_equal(r["bridge_ids"], [2])
        np.testing.assert_array_equal(r["pyramid_sources"], [[0,1]])
        np.testing.assert_array_equal(r["rebuilt_pyramid_ids"], [0])
        np.testing.assert_array_equal(r["tet_regions"], [10]*6)
        np.testing.assert_array_equal(r["pyramid_regions"], [10])
        np.testing.assert_array_equal(r["pyramids"], [[0,1,4,3,8]])
        self.assertAlmostEqual(r["audit"]["volumes"].sum(), .5 + 3.2/6)
        expected = {(0,1,2),(3,4,5),(1,2,4,5),(0,2,3,5),(1,4,6),(0,1,6),
                    (3,4,7),(0,3,7),(4,6,7),(0,6,7)}
        self.assertEqual({tuple(sorted(f)) for f,_,n in r["audit"]["faces"] if n < 0},
                         expected)

    def test_mixed_paths(self):
        p = np.vstack((self.p, [1.,1.,.5], [.5,-.5,-.5]))
        t = np.vstack((self.t, [1,2,5,8], [1,5,4,8], [0,1,6,9]))
        r = build_transitions(p, tets=t, wedges=self.w, rebuild=True,
                              tet_regions=[10,10,10,20,20,30])
        np.testing.assert_array_equal(r["bridge_ids"], [2,-1])
        np.testing.assert_array_equal(r["retained_tet_ids"], [5])
        np.testing.assert_array_equal(r["tet_regions"], [30]+[10]*6)
        np.testing.assert_array_equal(r["pyramid_regions"], [10,20])

    def test_reject_bad_bridge(self):
        for t, tags, error in ((self.t[:2], [1,1], "unique bridge"),
                               (self.t[[0,1,2,2]], [1]*4, "unique bridge"),
                               (self.t, [1,1,2], "material")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                build_transitions(self.p, tets=t, wedges=self.w, tet_regions=tags, rebuild=True)
        with self.assertRaisesRegex(ValueError, "common apex"):
            build_transitions(self.p, tets=self.t, wedges=self.w)

    def test_nonvisible_center(self):
        self.p[6] = [0.,-1.,0.]
        self.p[7] = [0.,-4.,1.]
        with self.assertRaises(ValueError):
            self.build()

    @unittest.skipUnless(find_spec("meshio"), "requires meshio")
    def test_real_vtu_and_failed_publication(self):
        import meshio

        r = self.build()
        args = {key: r[key] for key in ("points","tets","wedges","pyramids")}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.vtu"
            with self.assertRaises(ValueError):
                write_transition_vtu(path, **args, regions=[1])
            tags = [10]*6+[20,10]
            write_transition_vtu(path, **args, regions=tags)
            m = meshio.read(path)
            self.assertEqual([c.type for c in m.cells], ["tetra","wedge","pyramid"])
            np.testing.assert_array_equal(np.concatenate(m.cell_data["region"]), tags)
            with self.assertRaises(FileExistsError):
                write_transition_vtu(path, **args, regions=tags)
            path.unlink()
            m.cells[0].data[0,0] = 0
            with patch("meshio.read", return_value=m), self.assertRaisesRegex(ValueError, "readback"):
                write_transition_vtu(path, **args, regions=tags)
            self.assertFalse(path.exists())
