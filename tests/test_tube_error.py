"""High-order radial error and local order closure at the FSI wall."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import adaptive_tet10 as order
from eonmesh import tube_error
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.schema import EXTERIOR, WALL, load_json
from eonmesh.tet10_subdivision import audit_recursive
from eonmesh.tri6 import EDGES

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class QuarticTests(unittest.TestCase):
    def test_signed_product_bounds_including_profile_kinks(self):
        rng = np.random.default_rng(8913)
        coords = np.vstack([rng.dirichlet([1, 1, 1], 500), np.eye(3)])
        weight = np.column_stack([coords**2, 2 * np.prod(coords[:, EDGES], axis=2)])
        for tag in (WALL, EXTERIOR):
            ref = tube_error.TubeRadius([[0.0, 1.0, 0.2], [1.0, 0.2, 0.5], [2.0, 2.0, 0.1]])
            for span in (0.4, 2.5):
                c = rng.normal(size=(48, 6, 3))
                c[:, :, 0] = rng.uniform(0.5 - span, 0.5 + span, size=(len(c), 6))
                bound = tube_error._upper(c, ref, tag, np.zeros(len(c)))
                q = weight @ c
                values = abs(np.hypot(q[:, :, 1], q[:, :, 2]) - ref(q[:, :, 0], tag))
                self.assertTrue(np.all(values.max(axis=1) <= bound))
        # A chord through a constriction would have zero error if one
        # interpolated only the endpoint radii.
        self.assertAlmostEqual(ref.departure(np.array([[0.0, 2.0]]), WALL)[0], 1.3)

    def test_midpoint_and_straight_face_closed_form(self):
        theta = 0.25
        c, s = np.cos(theta), np.sin(theta)
        p = np.array([[0.0, c, -s], [0.0, c, s], [1.0, c, s]])
        f = np.array([[0, 1, 2]])
        tags = np.array([WALL])
        m = p[f[:, EDGES]].mean(axis=2)
        ref = tube_error.TubeRadius([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])

        def measure():
            return tube_error.measure(p, f, tags, m, ref, tube_error.settings({}))[1]

        line = measure()
        self.assertAlmostEqual(line["max_witness_m"], 1 - c)
        self.assertAlmostEqual(line["max_upper_bound_m"], 1 - c, places=10)
        m[0, [0, 2], 1] = 1
        # The parabolic arc has squared radius
        # 1 - (1-c)^2 * t^2 * (1-t^2) on -1 <= t <= 1.
        actual = 1 - np.sqrt(1 - (1 - c) ** 2 / 4)
        arc = measure()
        self.assertEqual(arc["extruded_faces"], 1)
        with patch.object(
            tube_error, "_extrusion", return_value=(np.array([0]), np.array([np.inf]))
        ):
            full = measure()
        self.assertGreater(full["patches"], 10 * arc["patches"])
        self.assertAlmostEqual(full["max_upper_bound_m"], arc["max_upper_bound_m"], places=12)
        self.assertLessEqual(arc["max_witness_m"], actual + 1e-15)
        self.assertGreaterEqual(arc["max_upper_bound_m"], actual)
        self.assertLess(arc["max_upper_bound_m"] - arc["max_witness_m"], 2e-8)
        self.assertGreater(arc["deepest_subdivision"], 0)
        m[0, 2, 1] += 1e-6
        self.assertEqual(measure()["extruded_faces"], 0)

    def test_limits_rejected(self):
        for cfg in (
            dict(max_depth=False),
            dict(max_patches=0),
            dict(max_promotion_rounds=-1),
            dict(relative_gap=-0.1),
            dict(absolute_gap_m=np.inf),
            dict(skip=True),
        ):
            with self.assertRaises(ValueError):
                tube_error.settings(cfg)


class WallOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name) / "tube"
        cls.cfg = load_json(EXAMPLES / "adaptive-wall-bound.json")
        build(EXAMPLES / "wcn-fsi.json", cls.source)

    def test_old_lattice_can_pass_while_actual_surface_fails(self):
        cfg = dict(max_chord_error_m=2e-5, max_surface_error_m=2.77e-6)
        with self.assertRaisesRegex(ValueError, "surface error exceeds limit on face"):
            order._compute(self.source, cfg, None)
        cfg.update(max_surface_error_m=2.794e-6)
        _, _, _, row = order._compute(self.source, cfg, None)
        self.assertLess(row["final_max_sampled_error_m"], 2.77e-6)
        self.assertGreater(row["surface_bound"]["max_witness_m"], 2.79e-6)
        self.assertLessEqual(row["surface_bound"]["max_upper_bound_m"], cfg["max_surface_error_m"])
        cfg.update(surface_bound=dict(max_depth=0))
        with self.assertRaisesRegex(ValueError, "unresolved at depth limit"):
            order._compute(self.source, cfg, None)

    def test_budget_failure_no_partial_archive(self):
        dest = self.source.parent / "incomplete"
        for opts, msg in (
            (dict(surface_bound=dict(max_patches=300)), "patch budget"),
            (dict(surface_bound=dict(max_promotion_rounds=1)), "promotion budget"),
            (dict(max_elevated_cells=500), "cell budget"),
        ):
            with self.subTest(reason=msg), self.assertRaisesRegex(ValueError, msg):
                order.export(self.source, dict(self.cfg, **opts), dest)
            self.assertFalse(dest.exists())

    def test_transition_recovery_witness_replay_and_tampering(self):
        dest = self.source.parent / "orders"
        row = order.export(self.source, self.cfg, dest)
        self.assertEqual(order.verify(self.source, dest), row)
        summary = row["surface_bound"]
        self.assertEqual((row["tet4"], row["tet10"]), (1344, 600))
        self.assertEqual(
            [s["trigger"] for s in summary["promotion_history"]],
            ["wall_error", "jacobian", "jacobian"],
        )
        self.assertEqual(summary["precision_unresolved"], 0)
        mesh = meshio.read(dest / "volume.vtu")
        self.assertTrue(audit_recursive(mesh.points, mesh.cells_dict["tetra10"])["all_positive"])
        p, _, _, a, tags, _ = _load(self.source)
        geom = load_json(self.source / "recipe.json")["geometry"]
        ref = order._tube_targets(p, a, tags, 0.001, geom)[2]
        skin = meshio.read(dest / "boundaries.vtu")
        for block in skin.cells:
            data = {k: v[block.type] for k, v in skin.cell_data_dict.items()}
            mask = data["ErrorPatchCount"] > 0
            ids = data["SourceFaceID"][mask]
            b = data["WitnessBarycentric"][mask]
            np.testing.assert_allclose(b.sum(axis=1), 1)
            x = skin.points[block.data[mask]]
            if block.type == "triangle6":
                b = np.column_stack([b * (2 * b - 1), 4 * np.prod(b[:, EDGES], axis=2)])
            q = np.einsum("ij,ijk->ik", b, x)
            wanted = np.where(tags[ids] == WALL, ref(q[:, 0], WALL), ref(q[:, 0], EXTERIOR))
            actual = abs(np.linalg.norm(q[:, 1:], axis=1) - wanted)
            np.testing.assert_allclose(actual, data["WitnessError_m"][mask], atol=5e-17, rtol=0)
            self.assertTrue(np.all(actual <= data["ErrorUpperBound_m"][mask]))
            self.assertTrue(np.all(data["ErrorUpperBound_m"] <= self.cfg["max_surface_error_m"]))
        skin.cell_data["ErrorUpperBound_m"][0][0] += 1e-8
        skin.write(dest / "boundaries.vtu")
        row["sha256"]["boundaries.vtu"] = _hash(dest / "boundaries.vtu")
        _write_json(dest / "order.json", row)
        with self.assertRaisesRegex(ValueError, "geometry or labels"):
            order.verify(self.source, dest)
