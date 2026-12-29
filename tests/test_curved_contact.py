"""Continuous high-order surface checks and independent geometry replay."""

import itertools
import tempfile
import unittest
from pathlib import Path

import meshio
import numpy as np

from eonmesh import adaptive_tet10, quadratic_tet
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.curved_contact import (
    CurvedContactError,
    _controls,
    check_surface,
    settings,
)
from eonmesh.partition import _load
from eonmesh.tet10_quality import EDGE_ORDER
from eonmesh.tet10_subdivision import audit_recursive
from eonmesh.tri6 import children

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EDGES = np.array([[0, 1], [1, 2], [2, 0]])
PAIR = np.arange(6).reshape(2, 3)
TRIANGLE = np.eye(3, 3, -1)


def mids(p, f):
    return p[f[:, EDGES]].mean(axis=2)


def bulge(h):
    # q(x,y)=(x,y,0.8*x*y), tested over x,y>=0.1 and x+y<=0.45.
    # Its four mid-edge facets all have z=0 on that footprint. The true
    # maximum there is 0.0405 at (0.225,0.225), between lattice nodes.
    other = np.array([[0.1, 0.1, h], [0.35, 0.1, h], [0.1, 0.35, h]])
    p = np.vstack([TRIANGLE, other])
    m = mids(p, PAIR)
    m[0, 1, 2] = 0.2
    return p, m


def curved_ridge(f, height):
    p = np.vstack([TRIANGLE, [0.0, 1.0, 1.0 + height]])
    m = mids(p, f)
    x, y = m[:, :, 0], m[:, :, 1]
    m[:, :, 2] = 2 * x * (1 - x)
    m[1, :, 2] += y[1] * (y[1] + height)
    return p, m


class TraceTests(unittest.TestCase):
    def test_blossom_matches_polynomial(self):
        p, m = bulge(0.043)
        c, _ = _controls(p, PAIR, m)
        kids = children(c)
        # Undo this fixture's common power-of-two scaling.
        kids /= c[0, 1, 0]
        q = np.random.default_rng(259).dirichlet([1.0, 1.0, 1.0], 50)
        w = np.column_stack([q * q, 2 * np.prod(q[:, EDGES], axis=2)])
        points = w @ kids[0]
        x, y, z = points.transpose(2, 0, 1)
        np.testing.assert_allclose(z, 0.8 * x * y, atol=1e-16)

    def test_projection_hull_subdivision_near_miss_graze_and_crossing(self):
        rotation = np.array([[0.6, -0.8, 0.0], [0.0, 0.0, 1.0], [0.8, 0.6, 0.0]])
        for scale in (1e-180, 1.0, 1e180):
            for h in (0.04051, 0.0405, 0.03):
                with self.subTest(h=h, scale=scale):
                    p, m = bulge(h)
                    p, m = (p @ rotation + 2) * scale, (m @ rotation + 2) * scale
                    if h > 0.0405:
                        check = check_surface(p, PAIR, m)
                        self.assertGreater(check["deepest_subdivision"], 0)
                        self.assertGreater(check["pair_tests"], 1)
                        with self.assertRaises(CurvedContactError):
                            check_surface(p, PAIR, m, max_depth=0)
                    else:
                        with self.assertRaises(CurvedContactError) as failure:
                            check_surface(p, PAIR, m)
                        self.assertEqual(failure.exception.triangles, (0, 1))

    def test_shared_curved_edge_in_all_local_orders(self):
        for a in itertools.permutations([0, 1, 2]):
            for b in itertools.permutations([0, 1, 3]):
                with self.subTest(left=a, right=b):
                    f = np.array([a, b])
                    p, m = curved_ridge(f, 0.2)
                    check = check_surface(p, f, m)
                    self.assertEqual(check["shared_edge"], 1)
                    self.assertGreater(check["deepest_subdivision"], 0)
        # The two regular graphs also coincide off the common edge at y=0.6.
        f = np.array([[1, 0, 2], [0, 3, 1]])
        p, m = curved_ridge(f, -0.6)
        with self.assertRaisesRegex(CurvedContactError, "contact"):
            check_surface(p, f, m)

    def test_vertex_cones_and_illegal_touch(self):
        f = np.array([[0, 1, 2], [4, 0, 3]])
        p = np.vstack([TRIANGLE, [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        self.assertEqual(check_surface(p, f, mids(p, f))["shared_vertex"], 1)
        p[3] = [0.25, 0.25, 0]
        with self.assertRaises(CurvedContactError):
            check_surface(p, f, mids(p, f))
        p = np.vstack([TRIANGLE, -TRIANGLE])
        with self.assertRaises(CurvedContactError):
            check_surface(p, PAIR, mids(p, PAIR))

    def test_singular_patch_and_inconsistent_midside_rejected(self):
        f = np.array([[0, 1, 2]])
        m = mids(TRIANGLE, f)
        m[0, 0] = [0.9, 0.0, 0.0]
        with self.assertRaises(CurvedContactError) as failure:
            check_surface(TRIANGLE, f, m, max_depth=5)
        self.assertEqual(failure.exception.triangles, (0,))
        f = np.array([[1, 0, 2], [0, 3, 1]])
        p, m = curved_ridge(f, 0.2)
        m[0, 0, 2] += 1e-12
        with self.assertRaisesRegex(ValueError, "shared midsides"):
            check_surface(p, f, m)
        for bad in (np.array([[0, 0, 1]]), np.array([[0, 1, 2], [2, 1, 0]])):
            with self.assertRaisesRegex(ValueError, "repeated|duplicate"):
                check_surface(p, bad, mids(p, bad))
        with self.assertRaises(ValueError):
            check_surface(p, f, m * np.nan)

    def test_limits_are_strict(self):
        for cfg in (dict(max_depth=True), dict(max_pairs=-1), dict(max_tests=1.5), dict(depth=1)):
            with self.assertRaises(ValueError):
                settings(cfg)
        p, m = bulge(0.043)
        with self.assertRaisesRegex(ValueError, "test budget"):
            check_surface(p, PAIR, m, max_tests=3)
        f = np.array([[0, 1, 2], [1, 0, 3], [1, 2, 3]])
        p = np.eye(4)[:, 1:]
        with self.assertRaisesRegex(ValueError, "candidate budget"):
            check_surface(p, f, mids(p, f), max_pairs=1)


class ElevationTests(unittest.TestCase):
    def test_positive_volume_jacobians_do_not_imply_separation(self):
        p, _ = bulge(0.03)
        p = np.vstack([p[:3], [0, 0, -1.0], p[3:], [0.1, 0.1, 1.03]])
        t = np.array([[0, 2, 1, 3], [4, 5, 6, 7]])
        target = [[0.5, 0.5, 0.2]]
        edges = [[1, 2]]
        # The first Tet10 is a quadratic shear with unit determinant.
        z = p[t[:, EDGE_ORDER]].mean(axis=2).reshape(-1, 3)
        z[np.all(z == [0.5, 0.5, 0.0], axis=1)] = target
        ten = np.column_stack([t, np.arange(8, 20).reshape(2, 6)])
        self.assertTrue(audit_recursive(np.vstack([p, z]), ten)["all_positive"])
        for selective in (False, True):
            with self.subTest(selective=selective):
                with self.assertRaises(CurvedContactError) as result:
                    if selective:
                        adaptive_tet10.elevate(
                            p, t, [10, 10], [3] * 8, edges, target, {"max_chord_error_m": 0.01}
                        )
                    else:
                        quadratic_tet.elevate(p, t, [10, 10], edges=edges, targets=target)
                self.assertEqual(result.exception.triangles, (0, 4))
        p[4:, 2] += 0.011
        r = adaptive_tet10.elevate(
            p, t, [10, 10], [3] * 8, edges, target, {"max_chord_error_m": 0.01}
        )[-1]
        self.assertEqual((r["tet10"], r["tet4"]), (1, 1))
        self.assertGreater(r["surface_contact"]["deepest_subdivision"], 0)

    def test_uniform_replay_and_rehashed_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out, data = [Path(tmp) / x for x in ("source", "out", "target.npz")]
            build(EXAMPLES / "regrid-tube.json", source)
            p, _, _, a, *_ = _load(source)
            edge = a.faces[:1, :2]
            np.savez(data, edges=edge, targets_m=p[edge].mean(axis=1) + 1e-9)
            with self.assertRaisesRegex(ValueError, "budget"):
                quadratic_tet.export(
                    source, out, prescription=data, surface_contact=dict(max_tests=1)
                )
            self.assertFalse(out.exists())
            row = quadratic_tet.export(
                source, out, prescription=data, surface_contact=dict(max_depth=8)
            )
            self.assertEqual(row["surface_contact"]["faces"], len(a.faces))
            self.assertEqual(row, quadratic_tet.verify(source, out, prescription=data))
            with self.assertRaisesRegex(ValueError, "receipt"):
                quadratic_tet.verify(source, out)
            path = out / "quadratic.vtu"
            v = meshio.read(path)
            v.points[-1, 0] += 1e-7
            v.write(path)
            row["sha256"] = _hash(path)
            _write_json(out / "quadratic.json", row)
            with self.assertRaisesRegex(ValueError, "geometry"):
                quadratic_tet.verify(source, out, prescription=data)
            (out / "extra.txt").write_text("extra")
            with self.assertRaisesRegex(ValueError, "archive"):
                quadratic_tet.verify(source, out, prescription=data)
