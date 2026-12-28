import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import cut_motion, cut_volume
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(find_spec("igl") and find_spec("scipy"), "requires libigl and SciPy")
class CutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "tet"
        build(EXAMPLES / "regrid-tube.json", self.src)
        self.p, self.t, self.r, self.a, self.tags, _ = _load(self.src)

    def test_both_partitions_material_volume_and_fields(self):
        fields = self.root / "fields.npz"
        np.savez(fields, nodal=self.p, cell_density=self.r)
        for name in ("grid", "voronoi"):
            out = self.root / name
            cfg = load_json(EXAMPLES / f"cut-{name}.json")
            row = cut_volume.export(self.src, cfg, out, fields)
            self.assertEqual(row, cut_volume.verify(self.src, out, fields))
            self.assertLess(row["source_coverage_error"], 1e-12)
            self.assertLess(row["target_coverage_error"], 1e-12)
            self.assertEqual(set(row["region_volumes_m3"]), {"10", "20"})
            with np.load(out / "polyhedra.npz") as z, np.load(out / "fragments.npz") as m:
                np.testing.assert_allclose(m["MaterialP1"], z["centroids"], atol=1e-16)
                np.testing.assert_allclose(m["DensityP0"], z["regions"])
                if name == "grid":
                    self.assertGreater(row["regular_core"], 0)
                    corners = (
                        np.asarray(cfg["origin_m"]) + m["GridIJK"][m["cell"]] * cfg["spacing_m"]
                    )
                    relative = (m["fragment_centroids"] - corners) / cfg["spacing_m"]
                    self.assertTrue(np.all((relative >= 0) & (relative <= 1)))
                else:
                    sites = np.asarray(cfg["sites_m"])
                    distance = np.linalg.norm(m["fragment_centroids"][:, None, :] - sites, axis=2)
                    np.testing.assert_array_equal(distance.argmin(axis=1), m["SiteID"][m["cell"]])
                data = dict(m)
            data["original"][0] += 1
            np.savez(out / "fragments.npz", **data)
            row["sha256"]["fragments.npz"] = _hash(out / "fragments.npz")
            _write_json(out / "cut.json", row)
            with self.assertRaisesRegex(ValueError, "arrays differ"):
                cut_volume.verify(self.src, out, fields)

    def test_recut_small_cells_and_mass(self):
        ids = np.unique(self.a.faces)
        d = np.zeros((2, len(ids), 3))
        d[0, :, 1:] = 0.09 * self.p[ids, 1:]
        d[0, :, 0] = -0.15 * self.p[ids, 0]
        path = self.root / "motion.npz"
        np.savez(
            path,
            node_ids=ids,
            displacement_m=d,
            cell_density=self.r,
            nodal=self.p,
            time_s=[0.1, 0.2],
        )
        dest = self.root / "moved"
        cfg = load_json(EXAMPLES / "moving-cut.json")
        report = cut_motion.export(self.src, path, cfg, dest)
        self.assertEqual(report, cut_motion.verify(self.src, path, dest))
        self.assertGreater(report["frames"][0]["agglomerated"], 0)
        for frame in report["frames"]:
            self.assertLess(max(frame["regional_mass_error"].values()), 1e-12)
            record = load_json(dest / f"frame_{frame['step']:06d}" / "cut.json")
            self.assertGreaterEqual(record["min_cell_fraction"], 0.01)
        (dest / "recut.pvd").write_text("<bad/>")
        with self.assertRaisesRegex(ValueError, "replay"):
            cut_motion.verify(self.src, path, dest)

    def test_ring_and_coincident_planes(self):
        sites = np.random.default_rng(4).uniform(
            [0, -0.0008, -0.0008], [0.002, 0.0008, 0.0008], size=(4, 3)
        )
        args = (self.p, self.t, self.r, self.tags)
        row = cut_volume.generate(*args, dict(method="voronoi", sites_m=sites.tolist()))[-1]
        self.assertGreater(row["rejected_merges"], 0)
        grid = dict(method="cartesian", spacing_m=0.0005)
        result = cut_volume.generate(*args, grid)[-1]
        self.assertAlmostEqual(result["volume_m3"] / self.a.volumes.sum(), 1)
        for opts in (
            dict(grid, max_fragments=200),
            dict(grid, max_plane_tests=1),
            dict(grid, min_volume_m3=1.0),
            dict(method="voronoi", sites_m=[[0, 0, 0]] * 2),
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                cut_volume.generate(*args, opts)
