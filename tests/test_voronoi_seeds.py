import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import cut_volume
from eonmesh.bundle import build
from eonmesh.partition import _load
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(find_spec("igl") and find_spec("scipy"), "requires libigl and scipy")
class LloydTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.src = Path(folder.name) / "source"
        self.dest = Path(folder.name) / "cut"
        self.fields = Path(folder.name) / "fields.npz"
        build(EXAMPLES / "regrid-tube.json", self.src)
        self.p, self.t, self.r, self.a, self.tags, _ = _load(self.src)
        self.args = self.p, self.t, self.r, self.tags

    def test_single_seed_moments_and_scoring(self):
        w = np.where(self.r == 10, 1.0, 3.0)
        data = dict(
            method="voronoi", site_count=1, lloyd=dict(iterations=2, require_convergence=True)
        )
        _, z, row = cut_volume.generate(*self.args, data, site_weight=w)
        f = z["fragments.npz"]
        weight = w * self.a.volumes
        x = self.p[self.t]
        centroid = np.average(x.mean(axis=1), weights=weight, axis=0)
        np.testing.assert_allclose(f["sites_m"][0], centroid, atol=1e-15)
        q = x - centroid
        value = ((q.sum(axis=1) ** 2).sum(axis=1) + (q * q).sum(axis=(1, 2))) / 20
        self.assertAlmostEqual(
            row["lloyd"]["steps"][-1]["mean_square_m2"] / np.average(value, weights=weight),
            1,
            places=11,
        )
        self.assertTrue(row["lloyd"]["converged"])

    def test_locked_finite_seeds_and_continuous_field(self):
        cfg = load_json(EXAMPLES / "cut-voronoi.json")
        cfg.update(lloyd=dict(locked=[0, 2], iterations=3, region_weights={"20": 4.0}))
        w = np.linspace(0.1, 1, len(self.t))
        np.savez(self.fields, site_weight=w, nodal=self.p, cell_density=self.r)
        report = cut_volume.export(self.src, cfg, self.dest, self.fields)
        self.assertEqual(report, cut_volume.verify(self.src, self.dest, self.fields))
        self.assertFalse(report["lloyd"]["converged"])
        scores = [s["mean_square_m2"] for s in report["lloyd"]["steps"]]
        self.assertTrue((np.diff(scores) < 0).all())
        with np.load(self.dest / "fragments.npz") as f, np.load(self.dest / "polyhedra.npz") as z:
            np.testing.assert_array_equal(f["sites_m"][[0, 2]], f["initial_sites_m"][[0, 2]])
            self.assertFalse(np.array_equal(f["sites_m"][1], f["initial_sites_m"][1]))
            np.testing.assert_allclose(f["MaterialP1"], z["centroids"], atol=1e-16)
            np.testing.assert_allclose(f["DensityP0"], z["regions"])

    def test_budget_invalid_and_strict(self):
        base = dict(method="voronoi", site_count=3)
        for bad in (
            dict(site_count=0),
            dict(site_count=181),
            dict(sites_m=[[0, 0, 0]]),
            dict(lloyd=dict(locked=[3])),
            dict(lloyd=dict(region_weights={"40": 1})),
            dict(lloyd=dict(relative_tolerance=-1)),
            dict(max_plane_tests=1),
            dict(lloyd=dict(iterations=0, require_convergence=True)),
        ):
            with self.assertRaises(ValueError):
                cut_volume.generate(*self.args, {**base, **bad})
        with self.assertRaisesRegex(ValueError, "weight"):
            cut_volume.generate(*self.args, base, site_weight=np.zeros(len(self.t)))
        with self.assertRaisesRegex(ValueError, "empty movable"):
            cut_volume.generate(
                *self.args, dict(method="voronoi", sites_m=[[0, 0, 0], [1, 0, 0]], lloyd={})
            )
