import json
import tempfile
import unittest
from pathlib import Path

import meshio
import numpy as np

from eonmesh.bundle import build
from eonmesh.config import load_json
from eonmesh.partition import check_partition, export_partition, partition_cells
from eonmesh.topology import _component_sizes

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PartitionTests(unittest.TestCase):
    def test_balance_and_ties(self):
        cells = np.arange(44).reshape(11, 4)
        points = np.zeros((44, 3))
        owner = partition_cells(points, cells, 4)
        self.assertEqual(np.bincount(owner).tolist(), [3, 3, 3, 2])
        np.testing.assert_array_equal(owner, partition_cells(points, cells, 4))
        with self.assertRaises(ValueError):
            partition_cells(points, cells, 12)

    def test_large_component_count(self):
        n = 10001
        owners = np.column_stack((np.arange(n - 1), np.arange(1, n))).ravel()
        paired = np.arange(len(owners) - 1) % 2 == 0
        self.assertEqual(_component_sizes(n, owners, paired), [n])
        paired[100] = False
        self.assertEqual(_component_sizes(n, owners, paired), [9950, 51])

    def test_partition_roundtrip_and_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_json(EXAMPLES / "tube-fsi.json")
            cfg["geometry"].update(sectors=8, radial_layers=2, axial_size=5)
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            source, output = root / "mesh", root / "parts"
            original = build(recipe, source)
            report = export_partition(source, output, 3)
            self.assertEqual(check_partition(source, output), report)
            self.assertEqual(sum(r["owned_cells"] for r in report["ranks"].values()),
                             original["tetrahedra"])
            self.assertEqual(sum(r["owned_points"] for r in report["ranks"].values()),
                             original["points"])
            self.assertGreater(report["cut_faces"], 0)
            owned = []
            for rank in range(3):
                m = meshio.read(output / f"rank-{rank:04d}-volume.vtu")
                gids = m.cell_data["GlobalCellID"][0]
                flags = m.cell_data["vtkGhostType"][0]
                owners = m.cell_data["OwnerRank"][0]
                np.testing.assert_array_equal(flags == 0, owners == rank)
                owned.extend(gids[flags == 0].tolist())
            self.assertEqual(sorted(owned), list(range(1, original["tetrahedra"] + 1)))
            with (output / "rank-0000-volume.vtu").open("ab") as f:
                f.write(b"tampered")
            with self.assertRaises((ValueError, RuntimeError, OSError)):
                check_partition(source, output)
