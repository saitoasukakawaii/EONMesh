import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.bundle import build, check
from eonmesh.centerline import Lines
from eonmesh.metric import field, file_values, stats
from eonmesh.config import load_json


class MetricTests(unittest.TestCase):
    def test_medit_file_order_and_positive_definite(self):
        matrix = [[4, .2, .3], [.2, 3, .4], [.3, .4, 2]]
        p = np.zeros((2, 3))
        m = field(p, {"mode": "anisotropic", "metric": matrix}, .001)
        np.testing.assert_array_equal(file_values(m), [[4, .2, 3, .3, .4, 2]] * 2)
        self.assertGreater(stats(m)["principal_size_range_recipe_units"][0], 0)
        for bad in ([[1, 0, 0], [1, 1, 0], [0, 0, 1]],
                    [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
                    [[1e-9, 0, 0], [0, 1, 0], [0, 0, 1]]):
            with self.assertRaises(ValueError):
                field(p, {"mode": "anisotropic", "metric": bad}, .001)

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy")
    def test_centerline_metric_axis_and_units(self):
        line = Lines(np.array([[0., 0, 0], [.002, 0, 0]]), np.array([[0, 1]]),
                     np.array([2]), np.array([.002, .002]), np.array([.001, .001]))
        m = field(np.array([[.001, 0, 0]]), {"mode": "anisotropic-centerline", "axial_ratio": 2},
                  .001, line)
        np.testing.assert_allclose(m[0], np.diag([.25, 1, 1]), rtol=1e-13)

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy")
    def test_neighbor_tensor_blend_spd_and_sign_invariance(self):
        points=np.array([[0.,0,0],[2.,0,0],[0,2.,0]])
        edges=np.array([[0,1],[0,2]])
        line=Lines(points,edges,np.array([2,2]),np.ones(3),np.ones(3))
        cfg={"mode":"anisotropic-centerline","axial_ratio":2,"metric_neighbors":2}
        x=np.array([[.5,.5,0]])
        m=field(x,cfg,1.,line)
        np.testing.assert_allclose(m[0],np.diag([.625,.625,1]),atol=1e-14)
        reverse=Lines(points,edges[:,::-1],np.array([2,2]),np.ones(3),np.ones(3))
        np.testing.assert_allclose(field(x,cfg,1.,reverse),m)
        self.assertGreater(np.linalg.eigvalsh(m).min(),0)
        with self.assertRaises(ValueError):
            field(x,{**cfg,"metric_neighbors":0},1.,line)

    @unittest.skipUnless(find_spec("scipy") and find_spec("igl") and
                         (find_spec("mmg3d") or shutil.which("mmg3d") or shutil.which("mmg3d_O3")),
                         "requires real MMG3D backend")
    def test_anisotropic_mmg_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            example = Path(__file__).resolve().parents[1] / "examples" / "mmg-fsi.json"
            cfg = load_json(example)
            cfg["adapt"] = {"mode": "anisotropic", "metric": [[1, .05, 0], [.05, 1.5, 0], [0, 0, 1.5]],
                            "preserve_surface": True,
                            "quality_guard": {"on_degradation": "rollback", "max_min_drop": 1,
                                              "max_p05_drop": 1, "max_mean_drop": 1}}
            cfg["quality"]["min_mean_ratio"] = 0
            path = root / "recipe.json"
            path.write_text(json.dumps(cfg))
            out = root / "mesh"
            self.assertEqual(build(path, out), check(out))
            self.assertTrue((out / "adaptation_metric.vtu").is_file())
            self.assertIn("metric", load_json(out / "adaptation.json"))
