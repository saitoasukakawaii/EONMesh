import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from eonmesh import cell_fill
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.polyhedral import triangulate
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class FanTests(unittest.TestCase):
    def test_collinear_edges_do_not_make_degenerate_triangles(self):
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        points = np.stack(
            [
                vertices * (1 - t) + np.roll(vertices, -1, axis=0) * t
                for t in (0.0, 0.25, 0.5, 0.75)
            ],
            axis=1,
        ).reshape(-1, 3)
        extra = []
        tri = triangulate(
            points, list(range(len(points))), points.mean(axis=0), np.array([0, 0, 1]), extra
        )
        self.assertEqual(len(extra), 1)
        a, b, c = np.vstack((points, extra))[np.asarray(tri).T]
        area = np.cross(b - a, c - a)[:, 2] / 2
        self.assertGreater(area.min(), 0.0)
        self.assertAlmostEqual(area.sum(), 1.0)


@unittest.skipUnless(find_spec("igl") and find_spec("scipy"), "requires libigl and SciPy")
class FillTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "src"
        build(EXAMPLES / "regrid-tube.json", self.src)
        self.cfg = load_json(EXAMPLES / "fitted-grid.json")

    def test_mixed_and_all_tet_cover_the_same_geometry(self):
        _, _, r0, a0, _, _ = _load(self.src)
        for all_tet in [False, True]:
            dest = self.root / str(all_tet)
            row = cell_fill.export(self.src, self.cfg, dest, all_tet=all_tet)
            self.assertEqual(row, cell_fill.verify(self.src, dest, all_tet=all_tet))
            self.assertLess(row["max_cell_volume_error"], 1e-11)
            self.assertGreater(row["min_tet_mean_ratio"], 0.05)
            self.assertGreater(row["improvement"]["accepted"], 0)
            self.assertGreater(row["min_tet_mean_ratio"], row["improvement"]["min_before"])
            if all_tet:
                _, _, regs, a, _, _ = _load(dest / "mesh")
                volumes = a.volumes
                self.assertEqual(row["hex8"] + row["pyramid5"], 0)
                row["tet4"] += 1
            else:
                mesh = meshio.read(dest / "volume.vtu")
                self.assertEqual(set(mesh.cells_dict), {"tetra", "pyramid", "hexahedron"})
                regs = np.concatenate(mesh.cell_data["RegionID"])
                volumes = np.concatenate(mesh.cell_data["Volume_m3"])
                mesh.cell_data["PolyID"][0][0] += 1
                mesh.write(dest / "volume.vtu")
                row["sha256"]["volume.vtu"] = _hash(dest / "volume.vtu")
            for tag in np.unique(r0):
                self.assertAlmostEqual(
                    volumes[regs == tag].sum() / a0.volumes[r0 == tag].sum(), 1.0
                )
            _write_json(dest / "fill.json", row)
            with self.assertRaisesRegex(ValueError, "differ"):
                cell_fill.verify(self.src, dest, all_tet=all_tet)

    def test_limits_fail_before_publish(self):
        dest = self.root / "reject"
        with self.assertRaisesRegex(ValueError, "below limit"):
            cell_fill.export(self.src, dict(self.cfg, fit={"min_mean_ratio": 0.99}), dest)
        self.assertFalse(dest.exists())
        with self.assertRaisesRegex(ValueError, "Cartesian"):
            cell_fill.export(self.src, load_json(EXAMPLES / "cut-voronoi.json"), dest)
        self.assertFalse(dest.exists())
