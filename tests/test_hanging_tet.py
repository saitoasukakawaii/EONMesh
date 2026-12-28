import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.hanging_tet import export, refine, verify
from eonmesh.partition import _load
from eonmesh.quality import analyze

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(find_spec("scipy"), "requires SciPy")
class HangingTests(unittest.TestCase):
    def test_pair_interior_or_material(self):
        from scipy.sparse import csr_matrix

        p = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        )
        t = np.array([[0, 1, 2, 3], [1, 0, 2, 4]])
        for region in (10, 20):
            r = np.array([10, region])
            a = analyze(p, t, r)
            tags = np.arange(len(a.faces)) + 1
            meshes, data, info = refine(p, t, r, tags, [True, False], nodal=p, density=r)
            cs = data["constraints.npz"]
            mat = data["operators.npz"]
            self.assertEqual(info["refined"], 1 if region == 10 else 2)
            self.assertEqual(info["slaves"], 3 if region == 10 else 0)
            self.assertLess(info["flux_patch_error"], 1.0e-13)
            self.assertEqual(cs["fine_faces"].shape, (1 if region == 10 else 0, 4, 3))
            x = meshes["hanging.vtu"].points
            K, P = (
                csr_matrix(
                    (mat[k + "_data"], mat[k + "_indices"], mat[k + "_indptr"]),
                    shape=mat[k + "_shape"],
                )
                for k in ("K", "P")
            )
            np.testing.assert_allclose(P @ x[cs["free"]], x)
            np.testing.assert_allclose(K.toarray(), K.T.toarray(), atol=1e-15)
            np.testing.assert_allclose(K @ np.ones(K.shape[0]), 0.0, atol=1e-14)
            self.assertEqual(set(meshes["boundaries.vtu"].cell_data["BoundaryID"][0]), set(tags))
        with self.assertRaisesRegex(ValueError, "marked"):
            refine(p, t, r, tags, [False, False])

    def test_archive_replays_operator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, fields, out = root / "base", root / "data.npz", root / "dest"
            build(EXAMPLES / "regrid-tube.json", source)
            p, t, r, *_ = _load(source)
            np.savez(
                fields,
                error=np.where(np.arange(len(t)) % 16 == 0, 2.0, 0.0),
                cell_density=r,
                nodal=p,
            )
            record = export(source, fields, {}, out)
            self.assertEqual(record, verify(source, fields, out))
            self.assertTrue(record["requires_constraints"])
            self.assertGreater(record["refined"], record["requested"])
            with np.load(out / "operators.npz") as z:
                mat = dict(z)
            mat["K_data"][0] += 0.01
            np.savez(out / "operators.npz", **mat)
            record["sha256"]["operators.npz"] = _hash(out / "operators.npz")
            _write_json(out / "hanging.json", record)
            with self.assertRaisesRegex(ValueError, "arrays differ"):
                verify(source, fields, out)
