import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import recombine, tet_march
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.quality import analyze
from eonmesh.schema import load_json
from eonmesh.wedge_recovery import settings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _parts(mesh, kind, back=None):
    ids = mesh.cells_dict[kind]
    if back is not None:
        ids = back[ids]
    return {tuple(sorted(f)) for f in ids.tolist()}


class RecombineTests(unittest.TestCase):
    def test_invalid(self):
        cfg = load_json(EXAMPLES / "recombine.json")
        for bad in [
            dict(layers=False),
            dict(min_full_coverage=1.1),
            dict(first_m=0),
            dict(max_angle_deg=90),
            dict(max_group_volume_error=-1),
        ]:
            with self.assertRaises(ValueError):
                settings(dict(cfg, **bad))

    @unittest.skipUnless(
        all(find_spec(k) for k in ("igl", "tetgen", "scipy")), "requires surface extras"
    )
    def test_permuted_mixed_staircase(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "stair"
            build(EXAMPLES / "stair-fsi.json", src)
            p, t, r, a, tags, _ = _load(src)
            rng = np.random.default_rng(594)
            order = rng.permutation(len(t))
            indices = rng.permutation(len(p))
            back = np.argsort(indices)
            new = indices[t[order]][:, [1, 2, 0, 3]]
            q = p[back]
            b = analyze(q, new, r[order])
            lookup = {tuple(sorted(f)): k for f, k in zip(indices[a.faces], tags, strict=True)}
            values = np.array([lookup[tuple(sorted(f))] for f in b.faces])
            cfg = load_json(EXAMPLES / "recombine.json")
            meshes, arr, info = recombine.generate(q, new, r[order], values, cfg)
            self.assertGreater(info["pyramid5"], 0)
            self.assertLess(info["full_area_coverage"], 1)
            reference = meshio.read(src / "layered.vtu")
            for kind in ("tetra", "pyramid", "wedge"):
                self.assertEqual(_parts(meshes["volume.vtu"], kind, back), _parts(reference, kind))
            mapping = arr["mapping.npz"]
            groups = mapping["mixed_to_tets"]
            row, col = np.nonzero(groups >= 0)
            np.testing.assert_array_equal(np.sort(groups[row, col]), np.arange(len(t)))
            np.testing.assert_array_equal(mapping["tet_to_mixed"][groups[row, col]], row)
            with self.assertRaisesRegex(ValueError, "coverage"):
                recombine.generate(p, t, r, tags, dict(cfg, min_full_coverage=1.0))


@unittest.skipUnless(find_spec("igl") and find_spec("scipy"), "requires libigl and SciPy")
class MarchTests(unittest.TestCase):
    def test_no_metadata_round_trip_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, mid, out = root / "source", root / "advanced", root / "mixed"
            build(EXAMPLES / "regrid-tube.json", src)
            p, t, r, a, tags, _ = _load(src)
            cfg = load_json(EXAMPLES / "insert-layers.json")
            row = tet_march.export(src, cfg, mid)
            self.assertEqual(row, tet_march.verify(src, mid))
            pure = mid / "mesh"
            self.assertFalse((pure / "fluid_prisms.npz").exists())
            self.assertEqual(row["wall_spacing"]["face_coverage"], 1.0)
            for stage in row["stages"]:
                self.assertGreaterEqual(stage["min_mean_ratio"] + 1e-14, stage["min_index_order"])
            q, c, m, b, labels, _ = _load(pure)
            np.testing.assert_array_equal(t[r == 20], c[m == 20])
            np.testing.assert_array_equal(p[t[r == 20]], q[c[m == 20]])
            self.assertAlmostEqual(a.volumes.sum() / b.volumes.sum(), 1.0)
            controls = load_json(EXAMPLES / "recombine.json")
            report = recombine.export(pure, controls, out)
            self.assertEqual(report, recombine.verify(pure, out))
            self.assertEqual(report["full_face_coverage"], 1.0)
            self.assertEqual(report["wedge6"] * 3, row["added_cells"])
            self.assertEqual(report["tet4"], len(t))
            self.assertLess(max(report["regional_volume_error"].values()), 1.0e-12)
            with self.assertRaisesRegex(ValueError, "quality"):
                tet_march.export(src, dict(cfg, min_mean_ratio=0.99), root / "bad")
            with self.assertRaisesRegex(ValueError, "no complete"):
                recombine.generate(q, c, m, labels, dict(controls, first_m=0.1))
            with np.load(out / "mapping.npz") as z:
                fields = dict(z)
            fields["mixed_to_tets"][0, 0] += 1
            np.savez(out / "mapping.npz", **fields)
            report["sha256"]["mapping.npz"] = _hash(out / "mapping.npz")
            _write_json(out / "recombine.json", report)
            with self.assertRaisesRegex(ValueError, "arrays differ"):
                recombine.verify(pure, out)
            row["output_cells"] -= 1
            _write_json(mid / "march.json", row)
            with self.assertRaisesRegex(ValueError, "receipt differs"):
                tet_march.verify(src, mid)
