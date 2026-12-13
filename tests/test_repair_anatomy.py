import itertools
import json
import tempfile
import unittest
from pathlib import Path
from importlib.util import find_spec

import numpy as np

from eonmesh.anatomy import audit
from eonmesh.bundle import build, check
from eonmesh.config import load_json
from eonmesh.quality import analyze
from eonmesh.repair import relocate, verify_geometry


def labelled_grid():
    shape = (7, 5, 7)
    dims = tuple(n + 1 for n in shape)
    points = np.indices(dims).reshape(3, -1).T.astype(float) * .001
    origins = np.indices(shape).reshape(3, -1).T
    x, y, z = origins.T
    labels = np.where((x == 0) | (x == 6) | (y == 0) | (y == 4), 4,
                      np.where(x < 3, 1, np.where(x > 3, 2,
                               np.where((y == 2) & ((z == 2) | (z == 4)), 5, 3))))
    cells = []
    for perm in itertools.permutations(range(3)):
        corners = np.vstack(([0, 0, 0], np.cumsum(np.eye(3, dtype=int)[list(perm)], axis=0)))
        ijk = origins[:, None, :] + corners
        tet = np.ravel_multi_index(ijk.transpose(2, 0, 1), dims)
        if np.linalg.det(corners[1:]) < 0:
            tet = tet[:, [1, 0, 2, 3]]
        cells.append(tet)
    return points, np.vstack(cells), np.tile(labels, 6)


class AnatomyTests(unittest.TestCase):
    def test_two_tears_and_direct_contact_rejection(self):
        p, t, ids = labelled_grid()
        q = audit(p, t, ids)
        self.assertTrue(q["strict_pass"], q["failures"])
        self.assertEqual(len(q["tears"]), 2)
        for tear in q["tears"]:
            self.assertAlmostEqual(tear["volume_m3"], 1e-9)
            for area in tear["lumen_contact_area_m2"].values():
                self.assertAlmostEqual(area, 1e-6)
        modified = ids.copy()
        modified[ids == 5] = 1
        modified[np.flatnonzero(ids == 3)[0]] = 5
        q = audit(p, t, modified)
        self.assertFalse(q["strict_pass"])
        self.assertIn("true and false lumen share faces outside explicit tears", q["failures"])

    @unittest.skipUnless(find_spec("igl"), "requires CGAL")
    def test_exact_collision_gate_on_reference(self):
        p, t, ids = labelled_grid()
        q = audit(p, t, ids, collision=True)
        self.assertTrue(q["strict_pass"], q["failures"])
        self.assertEqual(q["collision"], "passed")


class RepairTests(unittest.TestCase):
    def test_perturbed_tet_star_improves(self):
        # Four tets partition an equilateral simplex with one interior point.
        p = np.array([[0.,0,0], [1.,0,0], [.5,np.sqrt(3)/2,0],
                      [.5,np.sqrt(3)/6,np.sqrt(2/3)], [.46,.17,.03]])
        t = np.array([[4,1,2,3], [0,4,2,3], [0,1,4,3], [0,1,2,4]])
        r = np.full(4, 10)
        old = analyze(p, t, r)
        new, a, report = relocate(p, t, r, None, {"target": .9})
        self.assertGreater(a.mean_ratio.min(), old.mean_ratio.min() * 1.5)
        self.assertGreater(report["accepted_moves"], 0)
        np.testing.assert_array_equal(new[:4], p[:4])
        forged = new.copy()
        forged[0,0] += .001
        with self.assertRaisesRegex(ValueError, "locked"):
            verify_geometry(p, forged, t, r, None, {})

    def test_bundle_roundtrip_and_incompatible_stages(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_json(root / "examples" / "tube-fsi.json")
        cfg["geometry"].update(sectors=8, radial_layers=2, axial_size=5)
        cfg["repair"] = {"passes": 1, "max_moves": 30, "target": .9}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            recipe = d / "recipe.json"
            recipe.write_text(json.dumps(cfg))
            out = d / "mesh"
            self.assertEqual(build(recipe, out), check(out))
            self.assertTrue((out / "repair_before.vtu").is_file())
            receipt = load_json(out / "repair.json")
            self.assertGreaterEqual(receipt["after"]["mean_ratio"]["min"],
                                    receipt["before"]["mean_ratio"]["min"] - 1e-12)
            cfg["adapt"] = {"mode": "optimize"}
            recipe.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "fixed Tet4"):
                build(recipe, d / "invalid")
