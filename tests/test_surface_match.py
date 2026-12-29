"""Oriented triangle correspondence and local remeshing rollback."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import surface_certificate, surface_match
from eonmesh.schema import load_json
from eonmesh.surface_distance import Deviation, directed, settings
from eonmesh.surface_remesh import Reference, _Mesh, _suspects
from eonmesh.surface_remesh import settings as remesh_settings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def sheets():
    p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    p = np.vstack((p, p + [0, 0, 0.03]))
    return (p, np.array([[0, 1, 2], [3, 5, 4]])), (p, np.array([[0, 2, 1], [3, 4, 5]]))


class OrientedPolicyTests(unittest.TestCase):
    def test_settings(self):
        for bad in (True, -1.0, 181.0, np.inf):
            with self.assertRaises(ValueError):
                settings({"max_match_angle_deg": bad})
        for spec in (
            {"max_search_nodes": 1},
            {"max_match_angle_deg": 10, "max_search_nodes": 0},
            {"max_match_angle_deg": 0, "max_search_nodes": True},
        ):
            with self.assertRaises(ValueError):
                settings(spec)
        for value in (-1, False, 18, 0.5):
            with self.assertRaises(ValueError):
                remesh_settings({"max_deviation": 0.02, "local_retries": value})
        self.assertEqual(remesh_settings({"max_deviation": 0.02})["local_retries"], 0)

    def test_replay_checks_each_face_and_both_normals(self):
        a, b = sheets()
        cfg = settings({"max_match_angle_deg": 0})
        nodes = np.array([5, 0])
        proof = dict(
            nodes=nodes,
            cuts=np.empty((0, 2)),
            faces=np.array([0, 1]),
            pair=np.array([[0.0, 0, 0], [0, 0, 0.03]]),
        )
        angle = np.full(2, np.nan)
        u, r = surface_certificate.replay(a, b, proof, 0.03, cfg, angles=angle)
        np.testing.assert_allclose(u, 0.03)
        np.testing.assert_array_equal(angle, [0, 0])
        self.assertEqual(r["maximum_assigned_angle_deg"], 0.0)
        self.assertAlmostEqual(r["witness"]["distance_m"], 0.03)
        with self.assertRaisesRegex(ValueError, "witness violates"):
            surface_certificate.replay(
                a, b, {**proof, "faces": np.array([0, 0]), "pair": np.zeros((2, 3))}, 0.03, cfg
            )
        with self.assertRaisesRegex(ValueError, "cover violates"):
            surface_certificate.replay(a, b, {**proof, "nodes": np.array([5, 5])}, 0.03, cfg)
        with self.assertRaisesRegex(ValueError, "nearest point"):
            surface_certificate.replay(a, b, proof, 0.03, settings({}))

    def test_tree_search_matches_exhaustive_with_ties(self):
        rng = np.random.default_rng(518)
        b = rng.random((53, 3, 3))
        b[-1] = b[4]
        a = b[[4, 6, 12]]
        cfg = settings({"max_match_angle_deg": 35})
        match = surface_match.Match(a, b, cfg)
        p = rng.random((65, 3))
        p[0] = b[4].mean(axis=0)
        owner = np.arange(len(p)) % 3
        near = np.full(len(p), np.inf)
        target = np.argmin(match.source[owner] @ match.target.T, axis=1)
        q = np.zeros_like(p)
        with patch.object(surface_match, "_BLOCK", 11):
            match.restrict(p, owner, near, target, q, 2.0)
        self.assertEqual(target[0], 4)
        self.assertEqual(match.replaced, len(p))
        self.assertTrue(np.all(match.angles(owner, target) <= 35.0))
        for pt, idx, d in zip(p, owner, near):
            allowed = (match.target @ match.source[idx]) >= np.cos(np.deg2rad(35))
            self.assertAlmostEqual(d, surface_certificate._distance(pt, b[allowed]), places=12)
        np.testing.assert_allclose(np.linalg.norm(p - q, axis=1), near, atol=1e-13)

    def test_identify_surviving_faces_after_collapse(self):
        # Removal of the first two faces shifts both remaining wall indices.
        f = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [4, 5, 6], [4, 6, 7], [4, 7, 8]])
        mesh = _Mesh(np.zeros((9, 3)), f, np.array([3, 3, 3, 3, 3, 3]), None, None)
        failure = Deviation("test", np.array([1]), np.zeros((1, 3)))
        failure.direction = "to_input"
        self.assertEqual(_suspects(mesh, "collapsed", [(0, 1), (4, 5)], failure), {1})
        failure.faces = np.array([2])
        self.assertEqual(
            _suspects(mesh, "flipped", [(0, 1, None, None), (2, 3, None, None)], failure), {1}
        )


@unittest.skipUnless(find_spec("igl"), "requires libigl")
class OrientedGeometryTests(unittest.TestCase):
    def test_swapped_close_sheets_and_budget(self):
        a, b = sheets()
        u, v = Reference(*a), Reference(*b)
        self.assertLess(directed(u, v, 0.01, {})["distance_upper_bound"], 1e-12)
        cfg = settings({"max_match_angle_deg": 30})
        with self.assertRaisesRegex(Deviation, "normal-compatible"):
            directed(u, v, 0.01, cfg)
        with self.assertRaisesRegex(ValueError, "search budget"):
            directed(u, v, 0.031, dict(cfg, max_search_nodes=1))
        report = directed(u, v, 0.03, cfg)
        self.assertAlmostEqual(report["distance_upper_bound"], 0.03)
        self.assertEqual(report["normal_angle_deg"], 180.0)
        self.assertEqual(report["normal_match"]["rematched_samples"], 14)
        self.assertEqual(report["normal_match"]["maximum_deg"], 0.0)

    def test_reverse_misses_localized_to_previous_wall(self):
        a, b = sheets()
        mesh = _Mesh(*a, np.array([3, 3]), None, None)
        failure = Deviation("test", np.array([0]), np.array([[0.1, 0.1, 0.029]]))
        failure.direction = "from_input"
        self.assertEqual(_suspects(mesh, "projected", [(0, None), (3, None)], failure), {1})

    @unittest.skipUnless(
        all(find_spec(p) for p in ("scipy", "skimage", "vtk", "tetgen")), "requires branch extras"
    )
    def test_oriented_branch_and_local_recovery(self):
        from eonmesh.surface import prepare_surface

        geom = load_json(EXAMPLES / "branch-aligned-fsi.json")["geometry"]
        result = prepare_surface(geom, EXAMPLES / "branch.obj")
        r = result.report["remesh"]
        self.assertGreater(r["after"]["min"], r["before"]["min"])
        self.assertGreater(r["after"]["median"], r["before"]["median"])
        self.assertGreater(r["shortened_projection_trials"], 0)
        self.assertGreater(sum(r["locally_removed_proposals"].values()), 0)
        for side in ("from_input", "to_input"):
            self.assertLessEqual(r[side]["normal_match"]["maximum_deg"], 25 + 1e-9)
            self.assertLessEqual(
                r[side]["distance_upper_bound"],
                geom["surface_size"]["remesh"]["max_deviation"] + 1e-10,
            )
