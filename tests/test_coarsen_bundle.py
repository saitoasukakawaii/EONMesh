"""Independent manufactured tests for source-bound local coarsening."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh.bundle import _hash, build
from eonmesh.coarsen_bundle import export, restrict_cell_averages, verify
from eonmesh.quality import analyze


def make_source(root):
    # Four tetrahedra are the exact subdivision of a regular parent.
    p = np.array([[0., 0., 0.], [1., 0., 0.], [.5, np.sqrt(3)/2, 0.],
                  [.5, np.sqrt(3)/6, np.sqrt(2/3)], [.46, .17, .03]])
    t = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
    r = np.full(4, 10, dtype=int)
    a = analyze(p, t, r)
    # Closed single-fluid wall is a supported pure Tet4 bundle.
    np.savez_compressed(root/"input.npz", format=np.array(1), points=p,
                        cells=t, regions=r, exterior_faces=a.faces,
                        exterior_tags=np.full(len(a.faces), 3, dtype=int))
    (root/"recipe.json").write_text(json.dumps(
        dict(version=1, units="m", geometry=dict(type="tet_mesh", path="input.npz"))))
    source = root/"source"
    build(root/"recipe.json", source)
    return source, a.volumes


class CoarseningBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source, self.volumes = make_source(self.root)
        self.dest = self.root/"coarse"

    def test_publish_replay_and_conservative_components(self):
        receipt = export(self.source, self.dest, {"nodes": [4]})
        self.assertEqual(receipt["input_tetrahedra"], 4)
        self.assertEqual(receipt["output_tetrahedra"], 1)
        self.assertTrue(receipt["nested_coverage_verified"])
        self.assertFalse(receipt["restart_verified"])
        with patch("eonmesh.coarsen_bundle.coarsen", side_effect=AssertionError("search rerun")):
            self.assertEqual(verify(self.source, self.dest), receipt)
            values = np.array([[1., -1.], [2., 3.], [-4., 5.], [6., -2.]])
            coarse = restrict_cell_averages(self.source, self.dest, values)
        expected = (self.volumes[:, None]*values).sum(axis=0)/self.volumes.sum()
        np.testing.assert_allclose(coarse, expected[None], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(restrict_cell_averages(
            self.source, self.dest, np.ones(4)*7.), [7.], atol=1e-12)
        with np.load(self.dest/"lineage.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["point_ids"], np.arange(4))
            np.testing.assert_array_equal(f["cell_map"], np.zeros(4, dtype=int))
        with self.assertRaises(FileExistsError):
            export(self.source, self.dest, {})

    def test_protected_vertex_yields_verified_noop(self):
        receipt = export(self.source, self.dest, {"protected_nodes": [4]})
        self.assertEqual(receipt["operations"], [])
        self.assertEqual(receipt["output_tetrahedra"], 4)
        self.assertEqual(verify(self.source, self.dest), receipt)
        np.testing.assert_allclose(restrict_cell_averages(
            self.source, self.dest, np.arange(4.)), np.arange(4.), atol=1e-12)

    def test_forged_lineage_with_updated_hash_rejected(self):
        export(self.source, self.dest, {})
        np.savez_compressed(self.dest/"lineage.npz", point_ids=np.arange(4),
                            cell_map=np.array([0, 0, 1, 0]))
        path = self.dest/"coarsening.json"
        rec = json.loads(path.read_text())
        rec["lineage_sha256"] = _hash(self.dest/"lineage.npz")
        path.write_text(json.dumps(rec))
        with self.assertRaisesRegex(ValueError, "lineage differs"):
            verify(self.source, self.dest)

    def test_forged_operation_and_protected_node_rejected(self):
        rec = export(self.source, self.dest, {})
        path = self.dest/"coarsening.json"
        invalid = json.loads(json.dumps(rec))
        invalid["operations"][0]["old_cells"] = [0, 1, 2]
        path.write_text(json.dumps(invalid))
        with self.assertRaisesRegex(ValueError, "complete material star"):
            verify(self.source, self.dest)
        rec["settings"]["protected_nodes"] = [4]
        path.write_text(json.dumps(rec))
        with self.assertRaisesRegex(ValueError, "protected"):
            verify(self.source, self.dest)

    def test_invalid_settings_do_not_publish(self):
        for cfg in ({"nodes": [4, 4]}, {"nodes": [True]}, {"max_operations": 0}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                export(self.source, self.dest, cfg)
            self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
