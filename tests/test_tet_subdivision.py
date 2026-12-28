import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from eonmesh import subdivide_bundle as archive
from eonmesh import tet_subdivision as sub
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.quality import analyze

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class SubdivisionTests(unittest.TestCase):
    def test_every_edge_configuration_on_adjacent_tets(self):
        p = np.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        )
        t = np.array([[0, 1, 2, 3], [2, 1, 0, 4]])
        r = np.array([10, 20])
        a = analyze(p, t, r)
        edges, index, _ = sub._graph(p, t)
        labels = np.arange(len(a.faces)) + 1
        for mask in product((False, True), repeat=6):
            with self.subTest(mask=mask):
                active = np.zeros(len(edges), bool)
                active[index[0]] = mask
                x, c, old, parents, mid, _ = sub._batch(p, t, edges, index, active, 200)
                b = analyze(x, c, r[old])
                markers = sub._labels(b, r[old], sub._trace(a, r, labels, mid))
                np.testing.assert_array_equal(np.unique(markers), labels)
                np.testing.assert_allclose(np.bincount(old, weights=b.volumes), a.volumes)
                np.testing.assert_allclose(archive.prolong(p, parents), x)
                if all(mask):
                    self.assertEqual(np.count_nonzero(old == 0), 8)
                    np.testing.assert_allclose(b.volumes[old == 0] * 8, a.volumes[0])

    def test_recursive_path_and_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "base"
            build(EXAMPLES / "regrid-tube.json", source)
            p, t, r, a, labels, _ = _load(source)
            data = root / "fields.npz"
            err = np.where(np.arange(len(t)) % 16 == 0, 2.0, 0.0)
            np.savez(data, error=err, nodal=p * 2 + 1, cell_density=r)
            for method in ("longest", "all_edges"):
                dest = root / method
                record = archive.export(source, dict(method=method, levels=2), dest, data)
                self.assertEqual(record, archive.verify(source, dest, data))
                x, c, m, b, new, _ = _load(dest / "mesh")
                with np.load(dest / "lineage.npz") as z:
                    fields = dict(z)
                ids = fields["cell_parent"]
                np.testing.assert_array_equal(fields["cell_density"], m)
                np.testing.assert_allclose(fields["nodal"], x * 2 + 1, atol=1e-14)
                np.testing.assert_allclose(np.bincount(ids, weights=b.volumes), a.volumes)
                self.assertEqual(set(new), set(labels))
                self.assertTrue((np.bincount(ids)[err > 1] >= 4).all())
                if method == "longest":
                    self.assertGreater(len(record["stages"]), 2)
                    self.assertTrue(all(s["transition_cells"] == 0 for s in record["stages"]))
                fields["node_parents"][0, 0] += 1
                np.savez(dest / "lineage.npz", **fields)
                record["lineage_sha256"] = _hash(dest / "lineage.npz")
                _write_json(dest / "refinement.json", record)
                with self.assertRaisesRegex(ValueError, "lineage"):
                    archive.verify(source, dest, data)
            for cfg in (dict(max_cells=200), dict(method="longest", max_batches=1)):
                with self.assertRaises(ValueError):
                    archive.export(source, cfg, root / "reject", data)
                self.assertFalse((root / "reject").exists())
            with self.assertRaises(ValueError):
                archive.prolong(np.ones(3), np.array([[3, 0, 1, 2]]))
