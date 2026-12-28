import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh import dual_poly
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.polyhedral import audit
from eonmesh.profile_sweep import _HEX

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class DualTests(unittest.TestCase):
    def test_cube_and_reversed_or_missing_faces(self):
        p = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ]
        )
        labels = {tuple(sorted(f)): 3 for f in _HEX}
        for offset in (0, 3):
            obj = audit(p + offset, [_HEX], [10], labels)
            np.testing.assert_allclose(obj.fields["volumes"], 1.0)
            np.testing.assert_allclose(obj.fields["centroids"], 0.5 + offset)
            np.testing.assert_array_equal(obj.fields["convex"], [True])
        for faces in (_HEX[:-1], [_HEX[0][::-1], *_HEX[1:]], [f[::-1] for f in _HEX]):
            with self.assertRaises(ValueError):
                audit(p, [faces], [10], labels)
        with self.assertRaisesRegex(ValueError, "unmarked"):
            audit(p, [_HEX], [10], {})
        p[1, 2] += 0.1
        with self.assertRaisesRegex(ValueError, "nonplanar"):
            audit(p, [_HEX], [10], labels)

    def test_material_conservation_and_nonconvex_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "tube"
            build(EXAMPLES / "regrid-tube.json", src)
            p, t, r, a, tags, _ = _load(src)
            fields = root / "fields.npz"
            np.savez(fields, nodal=p, cell_density=r)
            for decompose in (False, True):
                out = root / str(decompose)
                row = dual_poly.export(src, {"split_nonconvex": decompose}, out, fields)
                self.assertEqual(row, dual_poly.verify(src, out, fields))
                self.assertEqual(row["interface_faces"], 3 * (a.neighbors >= 0).sum())
                if decompose:
                    self.assertEqual(row["nonconvex"], 0)
                    self.assertGreater(row["convex_piece_merges"], 0)
                    self.assertLess(row["cells"], len(t) * 4)
                else:
                    self.assertEqual(
                        row["cells"], sum(len(np.unique(t[r == tag])) for tag in [10, 20])
                    )
                with np.load(out / "polyhedra.npz") as z, np.load(out / "mapping.npz") as m:
                    np.testing.assert_allclose(z["centroids"], m["MaterialP1"], atol=1e-15)
                    np.testing.assert_allclose(z["regions"], m["DensityP0"])
                    np.testing.assert_array_equal(
                        z["regions"][m["tet_corner_to_dual"]], np.repeat(r[:, None], 4, axis=1)
                    )
                    changed = dict(z)
                changed["volumes"][0] *= 0.8
                np.savez(out / "polyhedra.npz", **changed)
                row["sha256"]["polyhedra.npz"] = _hash(out / "polyhedra.npz")
                _write_json(out / "dual.json", row)
                with self.assertRaisesRegex(ValueError, "arrays differ"):
                    dual_poly.verify(src, out, fields)
