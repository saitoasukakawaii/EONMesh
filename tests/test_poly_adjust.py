import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import dual_poly, poly_adjust
from eonmesh.bundle import build
from eonmesh.partition import _load
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _traces(a):
    pairs = {}
    for i in np.flatnonzero(a["tags"]):
        nodes = a["face_nodes"][a["face_offsets"][i] : a["face_offsets"][i + 1]]
        points = a["points"][nodes]
        key = tuple(sorted(map(tuple, points.tolist())))
        pairs[key] = (int(a["tags"][i]), int(a["owner"][i]), int(a["neighbor"][i]))
    return pairs


@unittest.skipUnless(find_spec("scipy"), "requires SciPy")
class DualAdjustment(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.src = self.path / "base"
        self.out = self.path / "adjusted"
        build(EXAMPLES / "regrid-tube.json", self.src)
        self.p, self.t, self.r, self.a, self.tags, _ = _load(self.src)

    def test_surface_identity_positive_cosines_and_transfer(self):
        density = np.sin(np.arange(len(self.r))) + 1.0
        fields = self.path / "input.npz"
        np.savez(
            fields, nodal=np.column_stack((self.p, np.ones(len(self.p)))), cell_density=density
        )
        options = load_json(EXAMPLES / "dual-improve.json")
        row = dual_poly.export(self.src, options, self.out, fields)
        self.assertEqual(row, dual_poly.verify(self.src, self.out, fields))
        adjustment = row["optimization"]
        self.assertGreater(adjustment["collapsed_edges"], 0)
        self.assertGreater(adjustment["orthogonal_moves"], 0)
        self.assertGreater(adjustment["smooth_moves"], adjustment["orthogonal_moves"])
        self.assertEqual(adjustment["after"]["orthogonality_cosine"]["nonpositive"], 0)
        self.assertLess(adjustment["max_constant_error"], 1e-12)
        initial = dual_poly.generate(self.p, self.t, self.r, self.tags, {})[1]["polyhedra.npz"]
        with (
            np.load(self.out / "polyhedra.npz") as f,
            np.load(self.out / "mapping.npz") as m,
            np.load(self.out / "adjustment.npz") as events,
        ):
            a = dict(f)
            self.assertEqual(_traces(initial), _traces(a))
            np.testing.assert_allclose(m["MaterialP1"][:, 3], 1, atol=1e-13)
            np.testing.assert_allclose(m["MaterialP1"][:, :3], a["centroids"], atol=1e-15)
            self.assertLess(adjustment["relative_affine_error"], 1e-12)
            self.assertTrue(np.any(abs(m["DensityP0"] - m["InitialDensityP0"]) > 1e-7))
            for k in [10, 20]:
                idx = self.r == k
                dest = a["regions"] == k
                self.assertAlmostEqual(
                    (a["volumes"][dest] @ m["DensityP0"][dest])
                    / (self.a.volumes[idx] @ density[idx]),
                    1,
                    places=12,
                )
                self.assertGreaterEqual(
                    m["DensityP0"][dest].min() + 1e-12, m["InitialDensityP0"][dest].min()
                )
                self.assertLessEqual(
                    m["DensityP0"][dest].max(), m["InitialDensityP0"][dest].max() + 1e-12
                )
            values, errors = poly_adjust.remap(
                events, m["InitialDensityP0"], a["regions"], a["volumes"]
            )
            np.testing.assert_array_equal(values, m["DensityP0"])
            self.assertLess(max(errors.values()), 1e-11)
        with (self.out / "adjustment.npz").open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaises(ValueError):
            dual_poly.verify(self.src, self.out, fields)

    def test_convexity_and_strict_failure(self):
        options = dict(
            split_nonconvex=True,
            optimization=dict(collapse_below=0.6, passes=1, preserve_convex=False),
        )
        _, _, row = dual_poly.generate(self.p, self.t, self.r, self.tags, options)
        self.assertEqual(row["nonconvex"], 0)
        self.assertTrue(row["optimization"]["settings"]["preserve_convex"])
        with self.assertRaisesRegex(ValueError, "minimum orthogonality"):
            dual_poly.export(
                self.src,
                dict(optimization=dict(required_min_cosine=0.99, max_moves=0, max_collapses=0)),
                self.out,
            )
        self.assertFalse(self.out.exists())

    def test_zero_budget_identity_and_limits(self):
        data = (self.p, self.t, self.r, self.tags)
        a = dual_poly.generate(*data, {})[1]["polyhedra.npz"]
        b = dual_poly.generate(*data, dict(optimization=dict(max_moves=0, max_collapses=0)))[1][
            "polyhedra.npz"
        ]
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        for invalid in (
            dict(passes=True),
            dict(required_min_cosine=2),
            dict(max_outflow=1),
            dict(min_volume_fraction=0),
            dict(cosine_target=np.nan),
            dict(orthogonal_passes=-1),
            dict(search=0),
        ):
            with self.assertRaises(ValueError):
                poly_adjust.settings(invalid)
