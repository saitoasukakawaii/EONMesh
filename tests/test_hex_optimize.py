"""Tests for complete Q1 Hex8 node motion, wall profiles and quality gates."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

has_scipy = find_spec("scipy") is not None
if has_scipy:
    from eonmesh import centerline_hex as hx
    from eonmesh import hex_layers as hl
    from eonmesh import hex_optimize as opt
    from eonmesh import hex_quality as hq

compiler = bool(shutil.which("g++"))
has_hex = has_scipy and compiler and all(find_spec(k) for k in ("vtk", "igl"))
UNIT = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=float,
)


def tube(design, perturb=False):
    from eonmesh.hex_sections import Section, connect

    d = Section(4, 4, 2)
    angle = 2 * np.pi * np.arange(d.n) / d.n
    rim = np.c_[np.cos(angle), np.sin(angle), np.zeros(d.n)] * 2.5
    rows = d.interpolate(np.stack([rim + [0.0, 0.0, h] for h in (0.0, 0.6, 1.2, 1.8)]))
    v = rows.reshape(-1, 3)
    if perturb:
        v[d.size + d.hub[2, 2]] += [0.16, 0.07, -0.1]
    c, w, _ = connect(d, d)
    c = np.vstack([c + i * d.size for i in range(3)])
    w = np.vstack([w + i * d.size for i in range(3)])
    f = np.vstack([d.quads[:, ::-1], d.quads + 3 * d.size])
    m = np.repeat([1, 2], len(d.quads)).astype("i4")
    x = v[np.unique(w)].copy()
    x[:, :2] *= 1 + design.depth_mm / 2.5
    return hl.stack(v, c, w, x, f, m, design.heights(np.full(len(x), design.depth_mm)))


@unittest.skipUnless(has_scipy, "SciPy required")
class LayerTest(unittest.TestCase):
    def test_exact_geometric_and_constricted(self):
        profile = hl.LayerDesign()
        self.assertAlmostEqual(profile.depth_mm, 1.2979341056)
        depth = np.array([profile.depth_mm, 0.8, 0.4, 0.21])
        lengths = profile.heights(depth)
        np.testing.assert_allclose(lengths.sum(0), depth)
        np.testing.assert_allclose(lengths[:, 0], 0.05 * 1.2 ** np.arange(10))
        np.testing.assert_allclose(lengths[0], 0.05)
        self.assertGreater(lengths.min(), 0)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            profile.heights(np.array([0.05]))
        with self.assertRaises(ValueError):
            hl.LayerDesign(growth=0.98)

    def test_bad_quality_matrix_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid quality"):
            hq.evaluate(np.ones((12, 2)), np.array([0, 1]))
        with self.assertRaisesRegex(ValueError, "requires core"):
            hq.evaluate(np.ones((13, 1)), np.array([1]))
        data = np.ones((13, 2))
        data[0] = 0.0
        rep, flags = hq.evaluate(data, np.array([0, 1]))
        self.assertEqual(rep["metrics"]["JacobianLowerBound_mm3"]["fsi"]["failed"], 2)
        self.assertTrue(np.all(flags["fsi"] & 1))

    def test_projection_stays_on_own_side_of_flap(self):
        from eonmesh.hex_surface import project_one_ring

        # A global closest point query would pick the other sheet.
        a = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]])
        points = np.vstack([a, a + [0, 0, 0.06]])
        f = np.arange(6).reshape(2, 3)
        trial = points.copy()
        trial[0] = [0.25, 0.19, 0.055]
        trial[1] = [0.9, 0.5, 0.1]
        trial[5] = [-0.3, 0.9, 0.02]
        z = project_one_ring(points, f, trial)
        np.testing.assert_allclose(z[0], [0.25, 0.19, 0.0])
        np.testing.assert_allclose(z[1], [0.7, 0.3, 0.0])
        np.testing.assert_allclose(z[5], [0.0, 0.9, 0.06])
        self.assertTrue(np.all(hx.norm(z - points) <= hx.norm(trial - points) + 1.0e-12))
        with self.assertRaises(ValueError):
            project_one_ring(points, np.array([[0, 0, 1]]), trial)

    def test_mask_scopes_at_limits(self):
        levels = np.array([0, 1, 1])
        values = np.array([[r.fsi] * 3 for r in hq.RULES], dtype=float)
        values[0, :] = 1.0
        values[[2, 7], :] = 20.0
        values[[6, 8], :] = 0.15
        values[1, 2] = 0.69999
        report, mask = hq.evaluate(values, levels)
        self.assertEqual(mask["fsi"].tolist(), [4 + 64 + 128 + 256, 0, 2])
        self.assertFalse(report["fsi_pass"])
        self.assertEqual(report["metrics"]["Shape"]["fsi"]["n"], 1)
        self.assertEqual(report["metrics"]["Shape"]["general"]["n"], 3)
        self.assertEqual(report["counts"]["fsi"]["layers"]["failed"], 1)

    def test_transition_has_only_shared_quads(self):
        from eonmesh.hex_sections import Section, connect

        a = Section(8, 6, 2)
        for b in (Section(12, 6, 2), Section(8, 8, 2), Section(6, 6, 2), Section(8, 4, 2)):
            cells, skin, pairs = connect(a, b)
            n = a.size + b.size + len(pairs)
            self.assertEqual(len(np.unique(cells)), n)
            faces = np.vstack([a.quads[:, ::-1], b.quads + a.size, skin])
            q = np.vstack([cells[:, hq.FACES].reshape(-1, 4), faces[:, ::-1]])
            seen = {}
            for face in q:
                key = tuple(sorted(face))
                row = np.roll(face, -face.argmin())
                if key in seen:
                    prior = seen.pop(key)
                    np.testing.assert_array_equal(row, prior[[0, 3, 2, 1]])
                else:
                    seen[key] = row
            self.assertFalse(seen)
        with self.assertRaises(ValueError):
            connect(a, Section(9, 6, 2))
        with self.assertRaises(ValueError):
            connect(a, Section(10, 8, 2))
        with self.assertRaises(ValueError):
            connect(a, Section(12, 6, 2), [1, 2])


@unittest.skipUnless(has_scipy and compiler, "C++17 and SciPy required")
class SolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.exe = opt.compile_optimizer(cls.tmp.name, threads=2)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_pinned_planar_gradient(self):
        c = np.arange(8, dtype="i4")[None, :]
        x = UNIT.copy()
        x[6] += [0.44, -0.31, 0.0]
        locks = np.full(8, -2, "i4")
        locks[6] = -1
        planes = np.zeros_like(x)
        planes[6, 2] = 2.0
        y, h = opt.relocate(
            x,
            c,
            anchors=locks,
            planes=planes,
            memory=3,
            fsi_weight=5.0,
            iterations=50,
            threads=2,
            executable=self.exe,
        )
        self.assertLess(h[-1, 1], h[0, 1] * 1.0e-5)
        self.assertGreater(h[-1, 2], 0.99999)
        np.testing.assert_array_equal(y[locks < -1], x[locks < -1])
        self.assertEqual(y[6, 2], 1.0)

    def test_certificate_untangles(self):
        c = np.arange(8, dtype="i4")[None, :]
        x = UNIT.copy()
        x[6, 2] = -0.1
        locks = np.full(8, -2, "i4")
        locks[6] = -1
        y, h = opt.relocate(
            x,
            c,
            anchors=locks,
            memory=4,
            iterations=80,
            floor=0.0,
            feasibility=0.2,
            certificate=0.12,
            reference_mm=1.0,
            executable=self.exe,
        )
        self.assertGreater(h[-1, 2], 0.0)
        self.assertLess(h[-1, 1], h[0, 1] * 1.0e-5)
        self.assertGreater(y[6, 2], 0.1)

    def test_short_edge_and_pitch_controls(self):
        c = np.arange(8, dtype="i4")[None]
        x = UNIT.copy()
        x[[1, 2, 5, 6], 0] = 0.14
        fixed = np.array([-2, -1, -1, -2, -2, -1, -1, -2], "i4")
        y, h = opt.relocate(
            x,
            c,
            anchors=fixed,
            iterations=100,
            threads=2,
            executable=self.exe,
            core_edge_range_mm=(0.73, 1.27),
            edge_weight=25.0,
            angle_weight=0.3,
            target_relaxation=0.8,
            memory=4,
            fsi_weight=6.0,
        )
        self.assertGreater(np.linalg.norm(y[1] - y[0]), 0.7)
        self.assertLess(h[-1, 1], h[0, 1] * 0.01)
        with self.assertRaises(ValueError):
            opt.relocate(x, c, edge_weight=2.0, core_edge_range_mm=(0.25, 0.15))
        with self.assertRaises(ValueError):
            opt.relocate(x, c, target_relaxation=1.01)

    def test_guard_refines_interior_and_rejects_hidden_fold(self):
        # All corners and all 27 sampled determinants are positive. One
        # coefficient in the initial Bernstein hull is -18, but the
        # restricted hull certifies a strictly positive lower bound.
        v = np.array(
            [
                [0, -2, 0],
                [10, -4, -1],
                [4, 6, -2],
                [2, 2, 2],
                [-6, -2, 5],
                [8, -3, 4],
                [10, 3, 8],
                [4, 3, 7],
            ],
            dtype=float,
        )
        z = np.vstack([v, v[4:] + [0, 0, 5]])
        cells = np.array([np.arange(8), np.arange(4, 12)])
        bd = np.vstack([hq.FACES[[0, 2, 3, 4, 5]], hq.FACES[1:] + 4])
        audit = hx.native_check(z, cells, np.array([0, 1]), bd, np.array([1] * 5 + [3] + [1] * 4))
        self.assertGreater(audit[0, 0], 0.2)
        self.assertGreater(audit[0, 3], 0.0)
        self.assertEqual(audit[0, 4], 9.0)
        checked, _ = opt.relocate(
            v, cells[:1], certificate=0.01, det_barrier=0.02, iterations=0, executable=self.exe
        )
        np.testing.assert_array_equal(checked, v)
        # det=(1-4z)(1-3z) is positive at all 27 samples but negative
        # on (1/4, 1/3). The optimization guard must still reject it.
        folded = UNIT.copy()
        folded[4:, :2] *= [-3, -2]
        with self.assertRaisesRegex(ValueError, "certified starting"):
            opt.relocate(folded, cells[:1], certificate=0.01, det_barrier=0.02, executable=self.exe)

    def test_inverse_condition_matches_a_flat_orthogonal_hex(self):
        # Stretch/shape and the base energy cancel. Four short edges
        # each see eight long edges. All corners have identical condition.
        xyz = UNIT.copy()
        h = 0.068
        xyz[4:, 2] = h
        opts = dict(fsi_weight=1.0, iterations=0, executable=self.exe)
        _, h0 = opt.relocate(xyz, np.arange(8)[None], **opts)
        _, h1 = opt.relocate(xyz, np.arange(8)[None], angle_weight=1.0, **opts)
        inv = 3 / np.sqrt((2 + h * h) * (2 + 1.0 / (h * h)))
        edge = 32 * 0.22 * (1 / 2.94 - h) ** 2
        cond = 8 * 0.45 * (0.262 - inv) ** 2
        self.assertAlmostEqual(h1[0, 1] - h0[0, 1], edge + cond, places=10)

    def test_late_bounded_objective_and_guard(self):
        xyz = UNIT.copy()
        xyz[6, 2] = 0.13
        c = np.arange(8)[None]
        opts = dict(iterations=0, angle_weight=0.88, executable=self.exe)

        def energy(**kw):
            return opt.relocate(xyz, c, **opts, **kw)[1][0, 1]

        start = energy()
        loss = energy(fsi_weight=1.0) - start
        self.assertGreater(loss, 0.0)
        guarded = energy(defect_weight=50.0, defect_target=0.49)
        self.assertGreater(guarded, start)
        bounded = energy(
            fsi_weight=1.0, focus=0.2, bounded_focus=True, defect_weight=50.0, defect_target=0.49
        )
        self.assertAlmostEqual(bounded - guarded, loss / (1.0 + loss / 0.04), places=10)
        with self.assertRaises(ValueError):
            energy(fsi_weight=2.0, bounded_focus=True)

    def test_independent_defect_penalty(self):
        cells = np.arange(8)[None]
        points = UNIT.copy()
        # Orthogonal but flat so the inverse-SJ objective is stationary.
        points[4:, 2] = 0.12
        locks = np.full(8, -2)
        locks[4:] = -1
        opts = dict(
            anchors=locks,
            shape=0.0,
            shear=0.0,
            diagonal=0.0,
            angular=0.0,
            iterations=120,
            memory=5,
            executable=self.exe,
        )
        same, _ = opt.relocate(points, cells, **opts)
        np.testing.assert_allclose(same, points)
        fixed, h = opt.relocate(points, cells, **opts, defect_weight=50.0, defect_target=0.535)
        self.assertGreater(fixed[4:, 2].min(), 0.24)
        self.assertLess(h[-1, 1], h[0, 1] * 1.0e-3)
        np.testing.assert_array_equal(fixed[locks == -2], points[locks == -2])
        with self.assertRaises(ValueError):
            opt.relocate(points, cells, **opts, defect_weight=5.0, defect_target=0.56)

    def test_target_and_margin_recovery(self):
        cells = np.arange(8)[None]
        x = UNIT.copy()
        x[6] = [1.2, 1.22, 0.11]
        locks = np.full(8, -2)
        locks[6] = -1
        y, history = opt.relocate(
            x,
            cells,
            anchors=locks,
            iterations=120,
            threads=2,
            reference_mm=1.0,
            certificate=0.72,
            det_barrier=0.24,
            angle_weight=0.75,
            fsi_weight=48.0,
            memory=5,
            executable=self.exe,
        )
        self.assertLess(history[-1, 1], 0.001 * history[0, 1])
        np.testing.assert_allclose(y, UNIT, atol=0.01)
        with self.assertRaises(ValueError):
            opt.relocate(x, cells, pitch_band=1.0)
        with self.assertRaises(ValueError):
            opt.relocate(x, cells, det_barrier=1.0)

    def test_outer_slip_with_constant_depth(self):
        c = np.arange(8, dtype="i4")[None, :]
        x = UNIT.copy()
        x[[2, 6], 0] += 0.25
        anchors = np.array([4, 5, 6, 7, -2, -2, -1, -2], "i4")
        planes = np.zeros_like(x)
        planes[6, 2] = 1.0
        y, h = opt.relocate(
            x,
            c,
            anchors=anchors,
            planes=planes,
            fsi_weight=40.0,
            focus=0.1,
            boundary_fractions=(0.05, 0.8),
            levels=np.array([1]),
            wall_motion_mm=0.38,
            tangent_mm=1.0,
            pitch_weight=3.0,
            iterations=60,
            threads=2,
            memory=4,
            executable=self.exe,
        )
        self.assertLess(h[-1, 1], h[0, 1] * 0.1)
        np.testing.assert_allclose(hx.norm(y[:4] - y[4:]), 1.0, atol=1.0e-9)
        np.testing.assert_array_equal(y[anchors == -2], x[anchors == -2])
        self.assertGreater(hx.norm(y[6] - x[6]), 0.12)
        self.assertLess(hx.norm(y[6] - x[6]), 0.38)
        self.assertEqual(y[6, 2], 1.0)
        with self.assertRaises(ValueError):
            opt.relocate(x, c, anchors=anchors, planes=planes, executable=self.exe)

    def test_wall_edge_targets_are_independent_of_core(self):
        # At ideal right angles the outer size objective can be tested in
        # isolation. Change tangential size while preserving both thickness
        # and every fixed point. A core-only band must not influence this cell.
        c = np.arange(8, dtype="i4")[None]
        x = UNIT.copy()
        x[:, 0] *= 0.8
        x[:, 1] *= 0.5
        anchors = np.array([4, 5, 6, 7, -2, -1, -1, -2])
        planes = np.zeros_like(x)
        planes[4:, 2] = 1.0
        args = dict(
            anchors=anchors,
            planes=planes,
            levels=np.array([1]),
            wall_motion_mm=0.35,
            core_edge_range_mm=(1.25, 1.5),
            edge_weight=500.0,
            diagonal=0.0,
            memory=4,
            executable=self.exe,
        )
        keep, _ = opt.relocate(x, c, **args)
        np.testing.assert_allclose(keep, x, atol=1.0e-12)
        y, _ = opt.relocate(x, c, **args, wall_edge_range_mm=(0.5, 0.5), wall_edge_weight=10.0)
        np.testing.assert_allclose(hx.norm(y[:4] - y[4:]), 1.0, atol=1.0e-11)
        np.testing.assert_allclose(hx.norm(y[4:] - np.roll(y[4:], 1, axis=0)), 0.5, atol=0.001)
        with self.assertRaises(ValueError):
            opt.relocate(x, c, **args, wall_edge_range_mm=(0.55, 0.4), wall_edge_weight=10.0)

    def test_wall_arrays_track_reordered_boundary_faces(self):
        v, c, level, f, m = tube(hl.LayerDesign())
        rng = np.random.default_rng(290)
        p = rng.permutation(len(c))
        r = rng.permutation(len(f))
        cells = c[p]
        surface = f[r, ::-1]
        tags = m[r]
        fields = hl.wall_fields(v, cells, level[p], surface, tags)
        sel = tags == hx.WALL
        owner = fields["FirstCellID"]
        np.testing.assert_array_equal(owner[~sel], -1)
        np.testing.assert_array_equal(level[p[owner[sel]]], 1)
        np.testing.assert_array_equal(
            np.sort(surface[sel], axis=1), np.sort(cells[owner[sel], 4:], axis=1)
        )
        np.testing.assert_allclose(fields["FirstEdgeMean_mm"][sel], 0.05)
        cos = np.cos(np.pi / 16)
        np.testing.assert_allclose(fields["FirstNormal_mm"][sel], 0.05 * cos)
        np.testing.assert_allclose(fields["DepthNormal_mm"][sel], hl.LayerDesign().depth_mm * cos)
        with self.assertRaises(ValueError):
            hl.wall_fields(v, c, level, f, np.zeros_like(m))

    def test_sweep_network_matches_a_straight_tube(self):
        from eonmesh.hex_bundle import collapse
        from eonmesh.hex_sections import Section
        from eonmesh.hex_sweep import Sweep, assemble

        d = Section(4, 4, 2)
        t = assemble({"main": Sweep((d,) * 4)}, [], {("main", 0): 1, ("main", 1): 2})
        design = hl.LayerDesign()
        args = tube(design)
        (v, _, _, outer, _, _), _ = collapse(*args)
        actual, zone = t.stack(v, outer, design)
        for before, after in zip(args, actual):
            np.testing.assert_allclose(before, after, atol=1.0e-12)
        np.testing.assert_array_equal(zone, np.ones(len(args[1])))
        with self.assertRaisesRegex(ValueError, "prescribed"):
            t.stack(v, outer, hl.LayerDesign(layers=8))

    def test_conforming_y_network_with_transitions(self):
        from eonmesh.hex_sections import Section
        from eonmesh.hex_sweep import End, Sweep, assemble

        a, b = Section(4, 4, 2), Section(6, 4, 2)
        tubes = {"p": Sweep((b, a), {0: (1,)}), "l": Sweep((a, a)), "r": Sweep((a, b))}
        ends = (End("p", 1, 2), End("l", 0, 2), End("r", 0, 2))
        tags = {("p", 0): 1, ("l", 1): 2, ("r", 1): 100}
        net = assemble(tubes, [ends], tags)
        # Count each oriented face, including every internal Y interface.
        surfaces = net.cells[:, hq.FACES].reshape(-1, 4)
        faces = np.vstack([surfaces, net.wall[:, ::-1], net.caps[:, ::-1]])
        _, ids, count = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        self.assertTrue(np.all(count == 2))
        pairs = faces[np.argsort(ids.ravel())].reshape(-1, 2, 4)
        a0 = pairs[:, 0]
        a1 = pairs[:, 1, ::-1]
        opposite = np.any([np.all(a0 == np.roll(a1, i, axis=1), axis=1) for i in range(4)], axis=0)
        self.assertTrue(opposite.all())
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            assemble(tubes, [], tags)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            assemble(tubes, [(*ends[:2], End("r", 0, 1))], tags)
        with self.assertRaisesRegex(ValueError, "repeated"):
            assemble(tubes, [(ends[0], ends[0], ends[1])], tags)

    def test_tangential_redistribution(self):
        from eonmesh.hex_surface import redistribute

        v = np.array([[i, j, 0.0] for j in range(3) for i in range(3)])
        v[4] += [0.26, -0.21, 0.0]
        f = np.array([[i, i + 1, i + 4, i + 3] for i in (0, 1, 3, 4)])
        w = np.zeros(9)
        w[4] = 1.0
        x = redistribute(v, f, lambda p: p, weights=w, target_mm=1.0, cycles=8)
        np.testing.assert_array_equal(x[w == 0], v[w == 0])
        np.testing.assert_allclose(x[4], [1, 1, 0], atol=0.01)
        with self.assertRaises(ValueError):
            redistribute(v, f, lambda p: p, weights=-w)

    def test_constraints_rejected(self):
        anchors = np.arange(8, dtype="i4")
        with self.assertRaises(ValueError):
            opt.relocate(UNIT, anchors[None], anchors=anchors, executable=self.exe)
        with self.assertRaises(ValueError):
            opt.relocate(UNIT, anchors[None], depth_bounds_mm=(0.1, 0.4), executable=self.exe)


@unittest.skipUnless(has_hex, "Hex dependencies required")
class BundleTest(unittest.TestCase):
    def test_profile_and_roundtrip(self):
        from eonmesh import hex_bundle as bundle
        from eonmesh.cli import main

        original = hl.LayerDesign(first_mm=0.05, growth=1.2, layers=3)
        args = tube(original, perturb=True)
        v, c, level, f, m = args
        perm = np.random.default_rng(33).permutation(len(c))
        shuffled = v, c[perm], level[perm], f, m
        bad = c.copy()
        bad[-1, 0] = bad[-1, 1]
        with self.assertRaises(ValueError):
            hl.columns(bad, level)
        core, heights = bundle.collapse(*shuffled)
        np.testing.assert_allclose(heights.sum(0), original.depth_mm)
        self.assertEqual(len(core[1]), np.count_nonzero(level == 0))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root / "source", root / "optimized"
            a = bundle.analyse(shuffled, original)
            bundle.export(src, shuffled, a)
            before = hx.sha(src / "fluid.msh")
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(
                    [
                        "optimize-hex",
                        str(src),
                        "-o",
                        str(out),
                        "--iterations",
                        "20",
                        "--threads",
                        "2",
                        "--first-mm",
                        ".05",
                        "--growth",
                        "1.2",
                        "--layers",
                        "10",
                        "--sweeps",
                        "2",
                        "--guard-fsi",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(before, hx.sha(src / "fluid.msh"))
            self.assertEqual(hx.verify(out)["layer_count"], 10)
            report = json.loads((out / "quality.json").read_text(encoding="utf-8"))
            sizes = report["sizing"]
            self.assertEqual(sizes["equal_first_1e_7_mm"], sizes["columns"])
            self.assertEqual(len(report["criteria"]["metrics"]), 13)
            self.assertIn("newly_passing_cells", report["metadata"]["optimization"])
            self.assertGreater(report["metadata"]["optimization"]["moved_core_nodes"], 0)
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["hex-quality", str(out), "--strict-fsi"])
            self.assertEqual(code, int(not report["fsi_pass"]))
            with self.assertRaises(ValueError):
                bundle.optimize_bundle(src, src)
            v1, c1, l1, f1, m1 = hx.readback(out)
            p1 = v1[np.unique(f1[m1 == hx.WALL])]
            p0 = v[np.unique(f[m == hx.WALL])]
            np.testing.assert_allclose(p0, p1, atol=1.0e-12)
            self.assertEqual(len(np.unique(c1)), len(v1))

    def test_mobile_wall_rims_and_strict_series(self):
        from eonmesh import hex_bundle as hb

        design = hl.LayerDesign()
        args = tube(design, perturb=True)
        old, c, lev, faces, tags = args
        ids = np.unique(faces[tags == hx.WALL])
        rim = np.intersect1d(np.unique(faces[tags != hx.WALL]), ids)
        mask = np.zeros(len(ids), bool)
        mask[21] = True
        new, info = hb.improve(
            args,
            design,
            iterations=24,
            threads=2,
            wall_motion_mm=0.1,
            pinned_wall=mask,
            strict_layers=True,
        )
        points, _, level, f, m = new
        wall = np.unique(f[m == hx.WALL])
        np.testing.assert_allclose(points[wall[np.searchsorted(ids, rim)]], old[rim], atol=1.0e-12)
        np.testing.assert_array_equal(points[wall[mask]], old[ids[mask]])
        self.assertGreater(info["moved_wall_nodes"], 0)
        self.assertLessEqual(info["wall_motion_mm"]["max"], 0.10000001)
        self.assertTrue(np.all(hx.native_check(*new) > 0))
        sizes = hl.sizing(*new[:3], design)
        self.assertEqual(sizes["geometric_columns_1e_7"], sizes["columns"])
        with self.assertRaisesRegex(ValueError, "total height"):
            hb.improve(args, hl.LayerDesign(layers=9), iterations=0, strict_layers=True)

    def test_guarded_sweep_matches_verdict_on_shuffled_layers(self):
        from eonmesh import hex_bundle as hb

        d = hl.LayerDesign(layers=4)
        v, c, level, f, m = tube(d, perturb=True)
        order = np.random.default_rng(12).permutation(len(c))
        args = v, c[order], level[order], f, m
        cols, _ = hl.columns(args[1], args[2])
        before = hb.analyse(args)
        updated, info = hb.improve(args, iterations=0, sweeps=4, threads=2, guard_fsi=True)
        after = hb.analyse(updated)
        for x, y in zip(args[1:], updated[1:]):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(v[cols[0]], updated[0][cols[0]])
        np.testing.assert_allclose(
            hx.norm(np.diff(v[cols], axis=0)), hx.norm(np.diff(updated[0][cols], axis=0))
        )
        self.assertGreater(info["guarded_nodes_moved"], 0)
        self.assertGreater(info["guarded_cells_checked"], 0)
        old, new = before[3]["fsi"] == 0, after[3]["fsi"] == 0
        self.assertTrue(old.any())
        self.assertTrue(new[old].all())
        self.assertEqual(int(np.count_nonzero(new & ~old)), info["newly_passing_cells"])
        self.assertGreaterEqual(after[1][:, 4].min() + 1.0e-12, before[1][:, 4].min())
        for i, field in enumerate(hq.RULES):
            use = args[2] == 0 if field.core_only else slice(None)
            sign = -1.0 if field.op == "<=" else 1.0
            lo = np.min(sign * before[2][i, use])
            hi = np.min(sign * after[2][i, use])
            self.assertGreaterEqual(hi + 1.0e-7, min(lo, sign * field.fsi), field.field)

    def test_guard_each_prevents_individual_regressions(self):
        from eonmesh import hex_bundle as hb

        v, c, level, f, m = tube(hl.LayerDesign(layers=4), perturb=True)
        order = np.random.default_rng(12).permutation(len(c))
        args = v, c[order], level[order], f, m
        cols, _ = hl.columns(args[1], args[2])
        old = hb.analyse(args)[3]
        new, info = hb.improve(args, iterations=0, sweeps=4, threads=2, guard_each=True)
        self.assertTrue(info["individual_criteria_guarded"])
        self.assertGreater(info["guarded_nodes_moved"], 0)
        np.testing.assert_array_equal(v[cols[0]], new[0][cols[0]])
        current = hb.analyse(new)[3]
        for scope in ("general", "fsi"):
            self.assertTrue(np.all((current[scope] & ~old[scope]) == 0), scope)

    def test_column_alignment_keeps_straight_lengths_and_pass_flags(self):
        from eonmesh import hex_bundle as hb

        d = hl.LayerDesign(layers=4)
        v, c, level, f, m = tube(d)
        cols, _ = hl.columns(c, level)
        # Tilt interior rows axially while preserving each radial length.
        movable = ~np.isin(cols[0], f[m != hx.WALL])
        line = cols[:, movable]
        origin = v[line[0]]
        delta = v[line] - origin
        turn = 0.12
        v[line] = origin + delta * np.cos(turn)
        v[line, 2] += hx.norm(delta) * np.sin(turn)
        args = v, c, level, f, m
        old = hb.analyse(args)[3]
        new, info = hb.improve(args, iterations=0, sweeps=3, threads=2, align_columns_mm=0.5)
        self.assertTrue(info["individual_criteria_guarded"])
        self.assertGreater(info["guarded_nodes_moved"], 0)
        self.assertEqual(info["alignment_pitch_mm"], 0.5)
        np.testing.assert_array_equal(v[f], new[0][f])
        np.testing.assert_allclose(
            hx.norm(np.diff(v[cols], axis=0)), hx.norm(np.diff(new[0][cols], axis=0))
        )
        hb.collapse(*new)
        before = hl.wall_fields(*args)["FirstNormal_mm"]
        after = hl.wall_fields(*new)["FirstNormal_mm"]
        self.assertGreater(float(after.mean()), float(before.mean()))
        flags = hb.analyse(new)[3]
        for name in ("general", "fsi"):
            self.assertFalse((flags[name] & ~old[name]).any())
        with self.assertRaisesRegex(ValueError, "positive wall pitch"):
            hb.improve(args, iterations=0, sweeps=1, align_columns_mm=-1.0)

    def test_guard_only_preserves_zone_ids_and_design(self):
        import meshio

        from eonmesh import hex_bundle as hb
        from eonmesh.cli import main

        design = hl.LayerDesign(layers=2)
        v, c, level, f, m = tube(design, perturb=True)
        perm = np.random.default_rng(7).permutation(len(c))
        args = v, c[perm], level[perm], f, m
        zone = (1 + perm % 2).astype("u1")
        labels = {"1": "first", "2": "second"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root / "source", root / "guarded"
            hb.export(
                src,
                args,
                hb.analyse(args, design),
                metadata={"zones": labels},
                extra_fields={"ZoneID": zone},
            )
            with contextlib.redirect_stdout(io.StringIO()):
                ret = main(
                    [
                        "optimize-hex",
                        str(src),
                        "-o",
                        str(out),
                        "--iterations",
                        "0",
                        "--sweeps",
                        "2",
                        "--guard-each",
                    ]
                )
            self.assertEqual(ret, 0)
            actual = meshio.read(out / "fluid.vtu")
            np.testing.assert_array_equal(actual.cells[0].data, c[perm])
            np.testing.assert_array_equal(actual.cell_data["ZoneID"][0], zone)
            report = json.loads((out / "quality.json").read_text(encoding="utf8"))
            self.assertEqual(report["sizing"]["target"]["layers"], 2)
            self.assertEqual(report["metadata"]["zones"], labels)
            self.assertTrue(report["metadata"]["optimization"]["individual_criteria_guarded"])

    def test_guard_rejects_missing_or_conflicting_modes(self):
        from eonmesh import hex_bundle as hb

        args = tube(hl.LayerDesign(layers=3))
        v, c, level, f, m = args
        with self.assertRaisesRegex(ValueError, "local sweeps"):
            hb.improve(args, iterations=0, guard_fsi=True)
        with self.assertRaisesRegex(ValueError, "local sweeps"):
            hb.improve(args, iterations=0, guard_each=True)
        for settings in ({"combined": True}, {"wall_motion_mm": 0.1}):
            with self.assertRaisesRegex(ValueError, "fixed walls"):
                opt.polish(v, c, level, hb.normals(v, f, m), guard_fsi=True, **settings)

    def test_guard_rejects_unverified_volume(self):
        with self.assertRaisesRegex(ValueError, "positive Jacobian bounds"):
            opt.polish(
                UNIT,
                np.array([[4, 5, 6, 7, 0, 1, 2, 3]], dtype="i4"),
                np.zeros(1, dtype="i4"),
                np.zeros_like(UNIT),
                guard_fsi=True,
            )

    def test_pitch_repair_preserves_passing_star_and_locked_surface(self):
        z, y, x = np.indices((3, 5, 5)).reshape(3, -1)
        v = np.c_[0.5 * x, 0.5 * y, np.array([0.0, 0.5, 0.55])[z]]
        p = np.flatnonzero((x < 4) & (y < 4) & (z < 2))
        c = p[:, None] + np.array([0, 1, 6, 5, 25, 26, 31, 30])
        levels = z[p]
        v[[37, 62], 0] += 0.061
        locked = np.ones(len(v), bool)
        locked[62] = False
        planes = np.zeros_like(v)

        def passing(points):
            a = np.ones((len(c), 5))
            xyz = points[c]
            rays = xyz[:, [1, 2, 3, 0, 5, 6, 7, 4]] - xyz
            lengths = np.c_[hx.norm(rays), hx.norm(xyz[:, 4:] - xyz[:, :4])]
            a[:, 2] = lengths.max(1) / lengths.min(1)
            # Orthogonal vertical columns have corner SJ equal to the
            # sine of the in-plane angle. Other edges use triple products.
            vec = xyz[:, [1, 0, 3, 2, 5, 4, 7, 6]] - xyz
            adj = xyz[:, [3, 2, 1, 0, 7, 6, 5, 4]] - xyz
            ray = xyz[:, [4, 5, 6, 7, 0, 1, 2, 3]] - xyz
            det = np.abs(np.sum(np.cross(vec, adj) * ray, axis=2))
            a[:, 0] = (det / (hx.norm(vec) * hx.norm(adj) * hx.norm(ray))).min(1)
            return hq.evaluate(hq.measure(points, c, a), levels)[0]["fsi_pass"]

        self.assertTrue(passing(v))
        r, history = opt.polish(
            v,
            c,
            levels,
            planes,
            guard_pitch_mm=0.5,
            wall_motion_mm=0.095,
            pinned=locked,
            threads=2,
            sweeps=3,
        )
        self.assertGreater(history[:, 2].sum(), 0)
        self.assertTrue(passing(r))
        np.testing.assert_array_equal(r[50:62], v[50:62])
        np.testing.assert_array_equal(r[63:], v[63:])
        self.assertLess(abs(r[62, 0] - 1.0), 0.011)
        self.assertAlmostEqual(np.linalg.norm(r[62] - r[37]), 0.05)
        with self.assertRaisesRegex(ValueError, "Pitch repair"):
            opt.polish(v, c, levels, planes, guard_pitch_mm=0.5)

    def test_combined_repair_pins_and_lengths(self):
        from eonmesh import hex_bundle as hb

        d = hl.LayerDesign(layers=4)
        v, c, levels, f, m = tube(d, perturb=True)
        pinned = np.zeros(len(v), bool)
        w = np.unique(f[m == hx.WALL])
        pinned[w[1::2]] = True
        p = hb.normals(v, f, m)
        # Displace one free column tangentially so the repair threshold is
        # crossed at the wall, while the column lengths stay unchanged.
        cols, _ = hl.columns(c, levels)
        free = ~pinned[cols[0]] & (hx.norm(p[cols[0]]) == 0)
        index = np.flatnonzero(free)[0]
        x, y0, _ = v[cols[0, index]]
        v[cols[:, index]] += np.array([-y0, x, 0.0]) * 0.182
        y, h = opt.polish(
            v,
            c,
            levels,
            p,
            target=0.43,
            trust=0.3,
            sweeps=3,
            threads=2,
            combined=True,
            wall_motion_mm=0.085,
            pinned=pinned,
        )
        np.testing.assert_array_equal(y[pinned], v[pinned])
        self.assertGreater(hx.norm(y[w] - v[w]).max(), 1.0e-6)
        self.assertTrue(np.all(hx.norm(y[w] - v[w]) <= 0.085 + 1.0e-12))
        self.assertGreater(h[:, 2].sum(), 0)
        self.assertGreater(hx.native_check(y, c, levels, f, m).min(), 0.0)
        self.assertLess(np.max(abs(np.sum(p * (y - v), axis=1))), 1.0e-12)
        np.testing.assert_allclose(
            hx.norm(np.diff(y[cols], axis=0)), hx.norm(np.diff(v[cols], axis=0))
        )

    def test_scaled_jacobian_center_can_control(self):
        # A strongly twisted hex whose centre is worse than all eight corners.
        v = (
            np.array(
                [
                    [0, 0, 0],
                    [3075, 5282, 6682],
                    [-4606, -1294, -5188],
                    [-4679, -1464, -5244],
                    [-18, -23, 16],
                    [2891, 5123, 6920],
                    [-5350, 466, -4608],
                    [-5052, -1464, -5086],
                ],
                dtype=float,
            )
            / 10000.0
        )
        z = np.vstack([v, 2 * v[4:] - v[:4]])
        cells = np.array([np.arange(8), np.arange(4, 12)])
        bd = np.vstack([hq.FACES[[0, 2, 3, 4, 5]], hq.FACES[1:] + 4])
        a = hx.native_check(z, cells, np.array([0, 1]), bd, np.array([1] * 5 + [3] + [1] * 4))[:1]
        center = hq.center_scaled_jacobian(v, cells[:1])[0]
        self.assertGreater(a[0, 0], center + 0.04)
        self.assertGreater(a[0, 4], 0.0)
        values = hq.measure(v, cells[:1], a)
        self.assertAlmostEqual(values[1, 0], center)
        self.assertAlmostEqual(values[9, 0], a[0, 0])

    def test_verdict_reference(self):
        v = UNIT.copy()
        c = np.arange(8, dtype="i4")[None, :]
        audit = np.ones((1, 5))
        values = hq.measure(v, c, audit)
        np.testing.assert_allclose(values.ravel(), [1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 90, 90])
        v[:, 2] *= 0.1
        audit[0, 2] = 10.0
        audit[0, [1, 3, 4]] = 0.1
        data = hq.measure(v, c, audit)
        self.assertAlmostEqual(data[6, 0], np.sqrt(3) * 0.1 / np.sqrt(2.01))
        self.assertAlmostEqual(data[5, 0], 1.0)


if __name__ == "__main__":
    unittest.main()
