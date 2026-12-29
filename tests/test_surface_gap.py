"""Opposing wall footprints, visibility and local sizing of a constriction."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from eonmesh import surface_gap
from eonmesh.bundle import build, check
from eonmesh.schema import load_json
from eonmesh.surface_size import _proximity, settings

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "narrow-channel.json"


def _pair(shift=0.9):
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [shift, 0.0, 0.1],
            [shift + 1.0, 0.0, 0.1],
            [shift, 1.0, 0.1],
        ]
    )


def _measure(x, tags=(3, 3), **options):
    f = np.arange(len(x)).reshape(-1, 3)
    sizes = np.ones(len(x))
    report = {}
    spec = dict(method="overlap", samples_per_gap=4)
    spec.update(options)
    _proximity(x, f, np.asarray(tags), sizes, spec, 0.001, report)
    return sizes, report.get("proximity_overlap", [{}])[-1]


class Projection(unittest.TestCase):
    def test_settings(self):
        cfg = load_json(EXAMPLE)["geometry"]["surface_size"]
        for edit in [
            dict(method="closest"),
            dict(max_pairs=0),
            dict(max_pairs=True),
            dict(max_pairs=1.5),
            dict(method="centroid", max_pairs=5),
        ]:
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "proximity"):
                settings({**cfg, "proximity": {**cfg["proximity"], **edit}})

    def test_normal_sweep_contains_brute_force_footprints(self):
        rng = np.random.default_rng(8794)
        x = rng.normal(size=(144 * 3, 3)) * 0.35
        f = np.arange(len(x)).reshape(-1, 3)
        a, b, c = x[f.T]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        ia, ib = np.triu_indices(len(f), k=1)
        k = np.einsum("ij,ij->i", n[ia], n[ib]) < -0.55
        all_pairs = list(surface_gap._probes(x, f, n, ia[k], ib[k], 0.25, dict(footprints=0)))
        self.assertGreater(len(all_pairs), 40)
        stats = dict(box_pairs=0, opposing_pairs=0)
        actual = {
            tuple(sorted((i, j)))
            for a, b in surface_gap._pairs(x, f, n, np.arange(len(f)), 0.25, 0.55, 20000, stats)
            for i, j in zip(a, b)
        }
        self.assertFalse({(i, j) for i, j, *_ in all_pairs} - actual)
        with self.assertRaisesRegex(ValueError, "budget"):
            list(
                surface_gap._pairs(
                    x, f, n, np.arange(len(f)), 0.25, 0.55, 3, dict(box_pairs=0, opposing_pairs=0)
                )
            )

    def test_shared_vertex_and_back_facing(self):
        f = np.array([[0, 1, 2], [0, 4, 5]])
        x = _pair()
        n = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
        self.assertFalse(
            list(
                surface_gap._pairs(
                    x, f, n, np.arange(2), 0.5, 0.7, 10, dict(box_pairs=0, opposing_pairs=0)
                )
            )
        )
        # Reversed walls face away from the open space.
        self.assertFalse(
            list(
                surface_gap._probes(
                    x,
                    np.arange(6).reshape(-1, 3)[:, ::-1],
                    -n,
                    np.array([0]),
                    np.array([1]),
                    0.5,
                    dict(footprints=0),
                )
            )
        )

    @unittest.skipUnless(find_spec("igl"), "requires libigl")
    def test_corner_overlap_misses_both_centroids_and_respects_scale(self):
        np.testing.assert_array_equal(_measure(_pair(), method="centroid")[0], np.ones(6))
        rng = np.random.default_rng(9329)
        for scale in [0.1, 1.0, 3.0]:
            mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            points = (_pair() * scale) @ mat + np.array([31.0, 15.0, -17.0])
            for ids in (np.arange(6), [5, 3, 4, 2, 0, 1]):
                sizes, stats = _measure(points[ids])
                self.assertAlmostEqual(stats["shortest_gap"], 0.1 * scale)
                np.testing.assert_allclose(sizes, 0.025 * scale)
                self.assertEqual(stats["visible_pairs"], 1)
                self.assertEqual(stats["tightened_vertices"], 6)

    @unittest.skipUnless(find_spec("igl"), "requires libigl")
    def test_zero_area_and_blocking_cap(self):
        for offset in (1.0, 1.3):
            sizes, stats = _measure(_pair(offset))
            np.testing.assert_array_equal(sizes, 1.0)
            self.assertEqual(stats["visible_pairs"], 0)
        barrier = np.array([[0.8, -0.2, 0.05], [1.4, -0.2, 0.05], [0.8, 0.4, 0.05]])
        sizes, stats = _measure(np.vstack((_pair(), barrier)), (3, 3, 1))
        np.testing.assert_array_equal(sizes, 1.0)
        self.assertEqual(stats["visible_pairs"], 0)
        self.assertGreater(stats["blocked_or_missed_rays"], 0)
        self.assertEqual(stats["blocked_or_missed_rays"], stats["rays"])

    @unittest.skipUnless(find_spec("igl") and find_spec("tetgen"), "requires surface extras")
    def test_closed_channel_localizes_refinement_after_flips(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "tube"
            self.assertEqual(build(EXAMPLE, root), check(root))
            report = load_json(root / "manifest.json")["surface_stages"]
            history = report["proximity_overlap"]
            self.assertLess(history[-1]["shortest_gap"], 0.121)
            self.assertGreaterEqual(history[-1]["shortest_gap"], 0.12 - 1e-12)
            self.assertEqual(history[-1]["triangles"], report["surface_triangles"])
            self.assertGreater(report["coplanar_flips"]["accepted"], 0)
            m = meshio.read(root / "boundaries.vtu")
            p = m.points * 1000
            f = m.cells[0].data
            edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            le = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
            self.assertLessEqual(le[np.any(abs(p[edges, 0]) < 1e-12, axis=1)].max(), 0.061)
            self.assertGreater(le[np.all(abs(p[edges, 0]) > 0.6, axis=1)].mean(), 0.1)
