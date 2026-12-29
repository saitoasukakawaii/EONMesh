"""Regression tests for Q1 energies, topology, adaptive sweeps and the CLI."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

HAS_Q1 = shutil.which("g++") is not None and find_spec("scipy") is not None
HAS_HEX = HAS_Q1 and all(find_spec(k) for k in ("vtk", "igl", "meshio"))

if HAS_Q1:
    from eonmesh import centerline_hex as hx
    from eonmesh import hex_layers as hl
    from eonmesh import hex_topology as ht
    from eonmesh import hex_variational as hv


def lattice(n):
    p = np.indices((n + 1,) * 3).transpose(3, 2, 1, 0).reshape(-1, 3).astype(float)
    z = np.arange(len(p)).reshape((n + 1,) * 3)
    j = z[:-1, :-1, :-1].ravel()
    s = n + 1
    c = j[:, None] + np.array([0, 1, s + 1, s, s * s, s * s + 1, s * s + s + 1, s * s + s])
    free = ((p > 0) & (p < n)).all(1)
    x = p.copy()
    x[free] += 0.19 * np.sin(np.pi * p[free] / n).prod(1)[:, None]
    x[free] += 0.11 * np.random.default_rng(1).uniform(-1.0, 1.0, (free.sum(), 3))
    return p, x, c, free


def cavity(n):
    a, _ = ht._template(n)
    vid, c = np.unique(a, return_inverse=True)
    c = c.reshape(-1, 8)
    q = (vid[:, None] >> np.arange(4)) & 1
    if n == 4:
        v = q @ np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    elif n == 3:
        xy = q[:, :3] @ np.array([[1.0, 0], [-0.5, 0.8660254], [-0.5, -0.8660254]])
        v = np.c_[xy, (q[:, 3] - 0.5) * np.where((q[:, :3] == 0).all(1), 2.4, 1.0)]
    elif n == 2:
        v = np.c_[
            q[:, 0] - q[:, 1], (q[:, 2:] - 0.5) * np.where((q[:, 0] == q[:, 1])[:, None], 2.0, 1.0)
        ]
    else:
        v = q[:, 1:].astype(float)
    return v, ht._orient(v, c)


def tube(radii, step=0.5, scramble=True):
    t = np.linspace(0, np.pi * 2, 96, endpoint=False)
    rings = []
    for i, r in enumerate(radii):
        x = np.c_[np.cos(t) * r, np.sin(t) * r, np.full(96, i * step)]
        if scramble and i > 0:
            x = np.roll(x[::-1] if i % 2 else x, i * 7, axis=0)
        rings.append(x)
    return rings


def cylinder(rings=1):
    from eonmesh import hex_resweep as hr
    from eonmesh import hex_sweep as sw

    d = hl.LayerDesign(0.18, 0.65, 1.25, 3)
    section = sw.Section(8, 8, rings)
    sweep = sw.Sweep((section,) * 9)
    plan = hr.Network({"T": sweep}, {}, {("T", 0): 1, ("T", 1): 2})
    topology = plan.build()
    e = np.linspace(0, 2 * np.pi, section.n, endpoint=False)
    unit = np.c_[np.cos(e), np.sin(e), np.zeros_like(e)]
    offsets = np.arange(9)[:, None, None] * np.array([0.0, 0.0, 1.0])
    v = section.interpolate(5.0 * unit + offsets).reshape(-1, 3)
    wall = ((5.0 + d.depth_mm) * unit + offsets).reshape(-1, 3)
    return d, plan, topology, v, wall


@unittest.skipUnless(HAS_Q1, "needs C++17 and SciPy")
class EnergyTest(unittest.TestCase):
    def test_matrix_chain_rule(self):
        p, x, c, free = lattice(3)
        rng = np.random.default_rng(821)
        w = np.array([[0.82, 0.02, -0.15], [0.15, 1.3, -0.19], [0.23, 0.11, 1.0]])
        targets = np.array([w * (0.85 + j * 0.012) for j in range(len(c))])
        direction = rng.normal(size=x.shape)
        h = 1.0e-6
        for method in hv.METHODS:
            with self.subTest(method=method):
                self.assertAlmostEqual(hv.energy(p @ w.T, c, w, method=method)[0], 0.0, places=11)
                f, g = hv.energy(x, c, targets, method=method)
                plus = hv.energy(x + h * direction, c, targets, method=method)[0]
                minus = hv.energy(x - h * direction, c, targets, method=method)[0]
                self.assertAlmostEqual(
                    (plus - minus) / (2 * h), float(np.sum(direction * g)), places=6
                )
                np.testing.assert_allclose(g.sum(0), 0.0, atol=1.0e-12)
                self.assertGreater(f, 0.0)

    def test_material_laws_on_dilation(self):
        p, _, c, _ = lattice(1)
        a = 1.4
        d = a**3
        expected = {
            "tmop": 0.25 * (d - 1.0) ** 2 / d,
            "hyperelastic": 1.5 * (a * a - 1.0) - np.log(d) + 0.75 * np.log(d) ** 2,
            "winslow": 0.5 * (3 * a - 3.0 - np.log(d)),
        }
        for method, value in expected.items():
            self.assertAlmostEqual(hv.energy(p * a, c, np.eye(3), method=method)[0], value)
        self.assertAlmostEqual(
            hv.energy(p * a, c, np.eye(3), method="winslow", weight=0.0)[0], 1.5 * (a - 1.0)
        )

    def test_inverted_or_invalid_input(self):
        p, x, c, free = lattice(2)
        for bad in [
            np.zeros((3, 3)),
            np.diag([-1.0, 1.0, 1.0]),
            np.full((3, 3), np.nan),
            np.ones(3),
        ]:
            with self.assertRaises(ValueError):
                hv.optimize(p, c, free, target=bad)
        with self.assertRaises(ValueError):
            hv.energy(-p, c, np.eye(3))
        with self.assertRaises(ValueError):
            hv.audit(p, c + 6)
        with self.assertRaises(ValueError):
            hv.optimize(x, c, free, levels=17)
        with self.assertRaises(ValueError):
            hv.optimize(x, c, free.astype(int))
        with self.assertRaises(ValueError):
            hv.energy(p, c, np.eye(3), weight=-1)
        fixed = np.zeros(len(x), bool)
        y, r = hv.optimize(x, c, fixed)
        np.testing.assert_array_equal(x, y)
        self.assertEqual(r["status"], "fixed")

    def test_parallel_scatter(self):
        p, x, c, free = lattice(9)
        a = hv.energy(x, c, np.eye(3))
        b = hv.energy(x, c, np.eye(3), threads=3)
        self.assertEqual(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_vcycle_reduces_residual(self):
        from eonmesh import hex_multigrid as mg

        p, x, c, free = lattice(10)
        matrix = mg.metric_graph(c, hv._targets(np.eye(3), len(c), None), free)
        cycle = mg.Hierarchy(matrix, levels=4, coarse_size=15)
        rhs = np.random.default_rng(621).normal(size=(matrix.shape[0], 3))
        y = cycle.apply(rhs)
        self.assertGreater(cycle.coarse_correction_norm, 0.0)
        self.assertGreaterEqual(len(cycle.shapes), 3)
        self.assertLess(np.linalg.norm(matrix @ y - rhs), np.linalg.norm(rhs) * 0.3)
        self.assertGreater(float(np.sum(y * rhs)), 0.0)
        np.testing.assert_allclose(y.T @ rhs, rhs.T @ y, atol=1.0e-10)

    def test_energy_and_constraints(self):
        p, x, c, free = lattice(9)
        for name in hv.METHODS:
            y, r = hv.optimize(
                x, c, free, method=name, target=np.eye(3), iterations=22, levels=4, threads=2
            )
            self.assertGreater(r["v_cycles"], 0)
            self.assertGreater(len(r["multigrid_levels"]), 2)
            self.assertTrue(np.all(np.diff(r["history"]) < 0.0))
            self.assertLess(r["energy_after"], r["energy_before"] * 1.0e-5)
            np.testing.assert_array_equal(y[~free], x[~free])
            self.assertGreater(hv.audit(y, c)[:, 4].min(), 0.97)
            self.assertLess(np.linalg.norm(y - p), np.linalg.norm(x - p) * 0.02)


@unittest.skipUnless(HAS_HEX, "requires Hex8 extras")
class ConnectivityTest(unittest.TestCase):
    def test_all_flips_with_permuted_cells(self):
        for k in (1, 2, 3, 4):
            with self.subTest(k=k):
                v, c = cavity(k)
                p = np.random.default_rng(k).permutation(len(v))
                u = v[np.argsort(p)]
                h = p[c[::-1, [1, 2, 3, 0, 5, 6, 7, 4]]]
                result = ht.flip(u, h, np.arange(k), steps=2)
                self.assertEqual(len(result.cells), 8 - k)
                self.assertTrue(result.changed.all())
                self.assertGreater(hv.audit(result.points, result.cells).min(), 0.0)
                self.assertAlmostEqual(
                    hv.audit(v, c)[:, 1].sum(), hv.audit(result.points, result.cells)[:, 1].sum()
                )
                bd = ht._boundary(h)
                # Introduced vertices become distinct only in the local mesh.
                mapped = {
                    tuple(sorted(result.point_parent[list(ids)]))
                    for ids in ht._boundary(result.cells)
                }
                self.assertEqual(set(bd), mapped)
                rev = ht.flip(result.points, result.cells, np.arange(8 - k), steps=1)
                self.assertEqual(len(rev.cells), k)
                self.assertGreater(hv.audit(rev.points, rev.cells).min(), 0.0)

    def test_cavity_locks(self):
        p, x, c, _ = lattice(2)
        for ids, kw in [
            ([0], dict(levels=np.ones(len(c)))),
            ([1, 0], dict(zones=np.arange(len(c)))),
            ([0, 0], {}),
            ([0, 7], {}),
            ([20], {}),
        ]:
            with self.assertRaises(ValueError):
                ht.flip(x, c, ids, **kw)
        e = ht.flip(p, c, [0])
        lock = e.point_parent < 0
        with self.assertRaises(ValueError):
            ht.flip(e.points, e.cells, np.flatnonzero(e.changed), pinned=lock)
        rev = ht.flip(e.points, e.cells, np.flatnonzero(e.changed), steps=0)
        np.testing.assert_array_equal(rev.points, p)
        self.assertEqual(len(rev.cells), len(c))

    def test_singular_defect_and_multiple_disjoint_cavities(self):
        from eonmesh.hex_singular import network

        p, x, c, _ = lattice(3)
        self.assertEqual(len(network(p, c).edges), 0)
        a = ht.flip(p, c, [0])
        b = ht.flip(a.points, a.cells, [25])
        before = network(b.points, b.cells)
        self.assertEqual(sum(len(w) - 1 for w in before.chains()), len(before.edges))
        # Each interior pillow adds twenty valence-three edges and three
        # preexisting interior rim edges become valence five.
        self.assertEqual(before.describe(b.points)["valences"], {"3": 40, "5": 6})
        out = ht.reconstruct(b.points, b.cells, objective="singular", steps=1)
        self.assertEqual(out.info["accepted"], 2)
        self.assertEqual(out.info["irregularity_reduction"], 46)
        self.assertEqual(len(network(out.points, out.cells).edges), 0)
        np.testing.assert_array_equal(out.points, p)

    def test_fairing_moves_only_chains_and_reduces_bending(self):
        from eonmesh.hex_singular import fair, network

        _, _, t, x, w = cylinder()
        net = network(x, t.cells)
        free = ~net.on_surface
        i = np.flatnonzero(free & (net.degree == 2))[0]
        x[i] += [0.12, -0.06, 0.03]
        y, r = fair(x, t.cells, net, free, mode="positive", iterations=5)
        self.assertGreater(r["accepted_nodes"], 0)
        self.assertLess(r["after"], r["before"])
        selected = (net.degree == 2) & free
        np.testing.assert_array_equal(x[~selected], y[~selected])

    def test_guard_rejects_new_bad_cells(self):
        from eonmesh.hex_guard import guard

        p, x, c, free = lattice(4)
        y = p.copy()
        y[62] += np.array([1.2, 0.8, 0.3])
        q, rec = guard(p, y, c, mode="each")
        self.assertTrue(np.allclose(q[~free], p[~free]))
        self.assertEqual(rec["new_fsi_violations"], 0)
        self.assertEqual(rec["new_general_violations"], 0)
        self.assertGreater(rec["rounds"], 1)
        self.assertGreater(hv.audit(q, c).min(), 0.0)

    def test_interface_pinning_and_guarded_solve(self):
        from eonmesh import hex_advanced as ha

        p, x, c, free = lattice(6)
        f = np.array(list(ht._boundary(c).values()))
        zones = (p[c].mean(1)[:, 0] > 3.0).astype("i4")
        mesh = x, c, np.zeros(len(c), "i4"), f, np.ones(len(f), "i4")
        ok = ha.constraints(mesh, zones)
        np.testing.assert_array_equal(ok, free & (p[:, 0] != 3.0))
        q, extra, rec = ha.adapt(mesh, zones=zones, method="multigrid", iterations=6)
        np.testing.assert_array_equal(q[0][~ok], x[~ok])
        np.testing.assert_array_equal(extra["ZoneID"], zones)
        self.assertLess(rec["accepted_energy"], rec["solve"]["energy_before"])
        self.assertGreater(rec["moved_points"], 0)
        self.assertEqual(rec["accept"]["new_fsi_violations"], 0)


@unittest.skipUnless(HAS_HEX, "requires Hex8 extras")
class SweepTest(unittest.TestCase):
    def test_transition_anchors_and_sequence(self):
        from eonmesh.hex_ogrid import Section, adaptive_sweep

        p = np.linspace(13.0, 22.0, 30)
        s = adaptive_sweep(p, 0.64, anchors={0: Section(6, 4, 2), 29: Section(10, 8, 2)})
        self.assertEqual(s.rows[0], s.rows[1])
        self.assertEqual(s.rows[-1], s.rows[-2])
        self.assertGreaterEqual(len(s.locations), 4)
        self.assertTrue(np.all(np.diff(sorted(s.locations)) >= 2))
        s.topology()
        for bad in [
            {30: Section(4, 4, 2)},
            {29: Section(6, 4, 4)},
            {0: Section(4, 4, 2), 2: Section(10, 8, 2)},
            {0: Section(4, 4, 2), 29: Section(9, 8, 2)},
        ]:
            with self.assertRaises(ValueError):
                adaptive_sweep(p, 0.64, anchors=bad)

    def test_rebuild_graded_taper(self):
        from eonmesh import hex_advanced as ha
        from eonmesh import hex_ogrid as og

        des = hl.LayerDesign(0.18, 0.65, 1.25, 3)
        rings = tube(np.r_[np.linspace(4.0, 2.8, 11), np.linspace(2.8, 4.0, 12)], step=0.61)
        args, s, info = og.rebuild(rings, design=des, iterations=3, levels=3, threads=2)
        v, c, layer, f, m = args
        self.assertGreaterEqual(len(s.locations), 2)
        self.assertEqual(sorted(set(m)), [1, 2, 3])
        self.assertTrue(ha.inspect(args, des)[1].min() > 0.0)
        cols, _ = hl.columns(c, layer)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(v[cols], axis=0), axis=2),
            np.broadcast_to((0.18 * 1.25 ** np.arange(3))[:, None], (3, cols.shape[1])),
            atol=1.0e-10,
        )
        self.assertEqual(len(s.rows), len(rings))

    def test_too_narrow_and_wrong_anchors(self):
        from eonmesh import hex_advanced as ha

        with self.assertRaises(ValueError):
            ha.from_recipe({"contours_mm": tube([2.0, 2.0]), "typo": 1})
        with self.assertRaises(ValueError):
            ha.from_recipe({"contours_mm": []})
        with self.assertRaises(ValueError):
            ha.from_recipe({"contours_mm": tube([2.0, 2.0]), "anchors": {"1": [1, 2, 3]}})
        with self.assertRaises(ValueError):
            ha.from_recipe({"contours_mm": tube([2.0, 2.0]), "layers": 0})

    def test_round_trip_network_and_resample(self):
        from eonmesh import hex_resweep as hr
        from eonmesh.hex_sections import Section
        from eonmesh.hex_sweep import Sweep

        d, plan, t, v, w = cylinder()
        other = hr.Network.parse(json.loads(json.dumps(plan.as_dict())))
        new, x, u = hr.resample(plan, t, v, w, other, d.depth_mm)
        np.testing.assert_array_equal(t.cells, new.cells)
        np.testing.assert_allclose(x, v, atol=1.0e-12)
        np.testing.assert_allclose(u, w, atol=1.0e-12)
        smaller = hr.Network({"T": Sweep((Section(6, 6, 1),) * 7)}, {}, plan.openings)
        base, p, q = hr.resample(plan, t, v, w, smaller, d.depth_mm)
        self.assertLess(len(p), len(x))
        self.assertGreater(hx.native_check(*base.stack(p, q, d)[0]).min(), 0.0)
        with self.assertRaises(ValueError):
            hr.resample(
                plan,
                t,
                v,
                w,
                smaller,
                d.depth_mm,
                stations={"T": [0.0, 4.0, 3.0, 4.0, 5.0, 6.0, 8.0]},
            )

    def test_ribbon_split_in_both_directions(self):
        from eonmesh import hex_strips as hs

        d, _, t, x, w = cylinder()
        s = hs.strips(t.wall)
        end = np.unique(s.groups[s.ends])
        closed = np.setdiff1d(s.groups, end)
        self.assertEqual(len(end), 32)
        self.assertEqual(len(closed), 8)
        for k in [end[0], closed[0]]:
            groups = [int(k)]
            mesh, p, u = hs.refine(t, groups, coordinates=(x, w), depth_mm=d.depth_mm)
            cells = mesh.stack(p, u, d)[0]
            self.assertGreater(hx.native_check(*cells).min(), 0.0)
            self.assertEqual(len(mesh.cells) - len(t.cells), 3 * np.count_nonzero(s.crossings == k))
            self.assertEqual(len(mesh.wall) - len(t.wall), 2 * np.count_nonzero(s.crossings == k))
            np.testing.assert_array_equal(hs.refine(t, groups).cells, mesh.cells)
        for bad in [[int(end[0]), int(closed[0])], [-1], [len(s.groups)], [], [1, 1]]:
            with self.assertRaises(ValueError):
                hs.refine(t, bad)

    def test_axial_refinement_checks(self):
        from eonmesh import hex_resweep as hr

        d, plan, t, x, w = cylinder(rings=2)
        top, p, W = hr.refine_rims(plan, {"T": [1, 5]}, coordinates=(x, w))
        self.assertEqual(len(top.wall) - len(t.wall), 128)
        self.assertEqual(len(top.cells), len(top.cell_zone))
        self.assertEqual(len(top.wall), len(top.wall_zone))
        # The insertion lines are degenerate before optimization. Verify
        # the complete pairing independently with a small radial offset.
        h = np.unique(top.wall)
        p[h] = W + d.depth_mm * hx.unit(p[h] - W)
        for bad in [{"T": [2, 3]}, {"U": [0]}, {"T": [7]}]:
            with self.assertRaises(ValueError):
                hr.refine_rims(plan, bad)
        vv = hv.audit(p, top.cells)
        self.assertGreater(vv[:, 1].min(), 0.0)
        np.testing.assert_array_equal(top.cells, hr.refine_rims(plan, {"T": [1, 5]}).cells)


@unittest.skipUnless(HAS_HEX, "requires Hex8 extras")
class BundleTest(unittest.TestCase):
    def test_upstream_spacing_and_core_with_advanced_fields(self):
        from eonmesh import hex_bundle as hb

        design, _, top, x, wall = cylinder()
        original, zones = top.stack(x, wall, design)
        v, c, lev, f, m = original
        after = hx.native_check(
            *original, core_smoothing={"passes": 1, "target": 0.7, "max_edge_fraction": 0.15}
        )
        fixed = np.union1d(f, c[lev > 0])
        np.testing.assert_array_equal(after[fixed], v[fixed])
        mesh = (after, c, lev, f, m)
        audit = hb.analyse(mesh, design)
        settings = dict(
            layers=3,
            growth=1.25,
            first_mm=0.18,
            wall_spacing={
                "min_first_fraction": 0.15 / 0.18,
                "max_first_fraction": 0.2 / 0.18,
                "max_growth_error": 1.0e-8,
                "min_coverage": 0.0,
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            import meshio

            dest = Path(tmp) / "case"
            hb.export(dest, mesh, audit, extra_fields={"ZoneID": zones}, wall_settings=settings)
            got = hx.verify(dest)
            self.assertEqual(got["wall_spacing"]["passing_faces"], len(top.wall))
            skin = meshio.read(dest / "boundaries.vtu").cell_data
            volume = meshio.read(dest / "fluid.vtu").cell_data
            self.assertIn("FirstNormal_mm", skin)
            self.assertTrue(np.all(skin["SpacingPass"][0][m == 3] == 1))
            self.assertTrue(np.all(skin["SpacingPass"][0][m != 3] == -1))
            np.testing.assert_array_equal(volume["ZoneID"][0], zones)
            self.assertIn("CornerScaledJacobian", volume)
            self.assertIn("FSIFailMask", volume)

    def test_recipe_and_advanced_cli(self):
        from eonmesh import hex_bundle as hb
        from eonmesh.cli import main

        def cli(*args):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc = main([str(a) for a in args])
            return rc, buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            src = work / "tube.json"
            rt = work / "input"
            options = dict(
                contours_mm=np.array(tube(np.linspace(3.0, 3.4, 9), step=0.75)).tolist(),
                profile="regular",
            )
            src.write_text(json.dumps(options), encoding="utf8")
            code, msg = cli("rebuild-ogrid", src, "-o", rt, "--iterations", 1)
            self.assertEqual(code, 0, msg)
            original, a, hsh = hb.read(rt)
            points, cells, layer, f, m = original
            self.assertEqual(layer.max(), 3)
            check = json.loads((rt / "quality.json").read_text("utf8"))
            self.assertEqual(check["size_window"]["wall_edges_mm"]["target"], [0.5, 0.8])
            code, msg = cli("hex-quality", rt, "--profile", "high-resolution", "--strict-size")
            self.assertEqual(code, 1)
            physical = json.loads(msg)["size_window"]
            self.assertFalse(physical["layer_count_ok"])
            self.assertFalse(physical["sizing_pass"])
            self.assertEqual(cli("hex-quality", rt, "--strict-size")[0], 1)
            sized = work / "sized"
            code, msg = cli(
                "optimize-hex",
                rt,
                "-o",
                sized,
                "--iterations",
                0,
                "--sweeps",
                2,
                "--guard-size",
                "regular",
                "--size-weight",
                1.9,
            )
            self.assertEqual(code, 0, msg)
            out = json.loads((sized / "quality.json").read_text("utf8"))
            for k in (
                "core_edges_mm",
                "core_equivalent_mm",
                "core_mean_edge_mm",
                "first_normal_mm",
            ):
                self.assertGreaterEqual(
                    out["size_window"][k]["in_range"], check["size_window"][k]["in_range"]
                )
            self.assertEqual(
                out["size_window"]["wall_edges_mm"]["in_range"],
                check["size_window"]["wall_edges_mm"]["in_range"],
            )
            self.assertEqual(
                cli("optimize-hex", rt, "-o", work / "bad", "--size-weight", 2.0)[0], 1
            )
            slide = work / "slide"
            code, msg = cli(
                "optimize-hex",
                rt,
                "-o",
                slide,
                "--iterations",
                0,
                "--sweeps",
                2,
                "--guard-size",
                "regular",
                "--projected",
                "--wall-motion-mm",
                0.026,
            )
            self.assertEqual(code, 0, msg)
            audit = json.loads((slide / "quality.json").read_text("utf8"))
            self.assertEqual(audit["checked_stack_surfaces"], 4)
            self.assertTrue(audit["metadata"]["optimization"]["projected"])
            self.assertEqual(cli("optimize-hex", rt, "-o", work / "bad", "--projected")[0], 1)
            fixed = np.union1d(f, cells[layer > 0])
            for method in ("multigrid", "singular", "topology"):
                dest = work / method
                opts = ["--method", method, "--iterations", "2"]
                if method == "multigrid":
                    opts += ["--target-mm", ".84", "--mg-levels", "3"]
                if method == "topology":
                    opts += ["--flip", "4"]
                code, msg = cli("adapt-hex", rt, "-o", dest, *opts)
                self.assertEqual(code, 0, msg)
                mapped, a2, _ = hb.read(dest)
                report = json.loads((dest / "quality.json").read_text("utf8"))
                self.assertEqual(report["metadata"]["source_sha256"], hsh)
                self.assertEqual(report["checked_stack_surfaces"], 4)
                self.assertEqual(report["sizing"]["layers"], 3)
                self.assertEqual(report["sizing"]["target"]["first_mm"], 0.18)
                self.assertAlmostEqual(a2[:, 1].sum(), a[:, 1].sum(), places=8)
                if method == "topology":
                    self.assertEqual(len(mapped[1]), len(cells) + 6)
                if method != "singular":
                    # File round trips convert mm to m and back.
                    np.testing.assert_allclose(
                        mapped[0][fixed], points[fixed], rtol=0, atol=2.0e-14
                    )
                np.testing.assert_allclose(mapped[0][mapped[3]], points[f], rtol=0, atol=2.0e-14)
                np.testing.assert_array_equal(mapped[4], m)
            for opts in [
                ("--zone", 123),
                ("--method", "singular", "--mg-levels", 4),
                ("--target-mm", 0),
                ("--flip", 3),
                ("--method", "topology", "--flip", len(cells) - 1),
            ]:
                code, msg = cli("adapt-hex", rt, "-o", work / "bad", *opts)
                self.assertEqual(code, 1, msg)
                self.assertFalse((work / "bad").exists())
            self.assertEqual(cli("adapt-hex", rt, "-o", rt)[0], 1)
            self.assertEqual(hsh, {name: hx.sha(rt / name) for name in hb.FILES})

    def test_explicit_zone_safety_and_empty_selection(self):
        from eonmesh import hex_advanced as ha

        d, net, t, x, w = cylinder()
        args, zone = t.stack(x, w, d)
        z = zone.copy()
        z[0] = 7
        with self.assertRaisesRegex(ValueError, "zone"):
            ha.adapt(args, zones=z, method="topology", cavity=[0, 1])
        with self.assertRaisesRegex(ValueError, "cell indices"):
            ha.adapt(args, selected=[])
        with self.assertRaises(ValueError):
            ha.adapt(args, method="invalid")
        with self.assertRaises(ValueError):
            ha.adapt(args, method="multigrid", levels=1)


@unittest.skipUnless(HAS_Q1, "needs C++17 and SciPy")
class PhysicalFitTest(unittest.TestCase):
    def test_projected_slide_guards(self):
        from eonmesh import hex_bundle as hb
        from eonmesh import hex_fit as hf

        design, _, top, x, w = cylinder()
        mesh, _ = top.stack(x, w, design)
        v, c, lev, f, m = mesh
        # Short tangent edges on a subset of interior columns. Keep
        # adjacent core edges below the protected size interval.
        v[:, 2] *= 0.54
        seq, _ = hl.columns(c, lev)
        cols = seq[:, np.isclose(v[seq[0], 2], 4 * 0.54)][:, ::5]
        v[cols, 2] += 0.092
        idx = seq[0, np.argsort(seq[-1])]
        lock = idx % 7 == 0
        moved, log = hb.improve(
            mesh,
            iterations=0,
            sweeps=4,
            wall_motion_mm=0.067,
            size_window=hf.REGULAR,
            projected=True,
            pinned_wall=lock,
            threads=2,
        )
        y = moved[0]
        self.assertGreater(log["moved_wall_nodes"], 0)
        self.assertLessEqual(log["wall_motion_mm"]["max"], 0.067 + 1.0e-10)
        np.testing.assert_array_equal(v[f[m != hx.WALL]], y[f[m != hx.WALL]])
        np.testing.assert_array_equal(v[idx[lock]], y[idx[lock]])
        np.testing.assert_allclose(
            hx.norm(np.diff(v[seq], axis=0)), hx.norm(np.diff(y[seq], axis=0)), atol=1.0e-10
        )
        hl.sizing(y, c, lev, design)

        def sizes(p):
            return hf.REGULAR.evaluate(p, hv.audit(p[0], p[1]))

        before = sizes(mesh)
        after = sizes(moved)
        for k, r in before.items():
            if not isinstance(r, dict):
                continue
            self.assertGreaterEqual(after[k]["in_range"], r["in_range"])
        self.assertGreater(after["wall_edges_mm"]["in_range"], before["wall_edges_mm"]["in_range"])
        with self.assertRaises(ValueError):
            hb.improve(mesh, iterations=0, sweeps=1, projected=True)
        with self.assertRaises(ValueError):
            hb.improve(mesh, iterations=1, sweeps=1, projected=True, size_window=hf.REGULAR)

    def test_projected_core_guards(self):
        from eonmesh import hex_bundle as hb
        from eonmesh import hex_fit as hf

        _, _, top, x, w = cylinder()
        mesh, _ = top.stack(x, w, hl.LayerDesign(0.18, 0.65, 1.25, 3))
        v, c, _, f, marks = mesh
        v[:, 2] *= 0.86
        v[np.isclose(v[:, 2], 4 * 0.86), 2] += 0.095
        y, log = hb.improve(mesh, iterations=0, sweeps=3, size_window=hf.REGULAR, projected=True)
        self.assertGreater(log["guarded_nodes_moved"], 0)
        np.testing.assert_array_equal(y[0][f[marks == hx.WALL]], v[f[marks == hx.WALL]])
        a = hf.REGULAR.evaluate(mesh, hv.audit(v, c))
        b = hf.REGULAR.evaluate(y, hv.audit(y[0], c))
        for k in ["core_equivalent_mm", "core_mean_edge_mm", "core_edges_mm", "first_normal_mm"]:
            self.assertGreaterEqual(b[k]["in_range"], a[k]["in_range"])
            self.assertGreaterEqual(b[k]["min"], min(a[k]["min"], a[k]["target"][0]) - 1.0e-9)
            self.assertLessEqual(b[k]["max"], max(a[k]["max"], a[k]["target"][1]) + 1.0e-9)

    def test_sizing_and_point_gradient(self):
        import subprocess

        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            prog = Path(tmp) / "fit_gradient.exe"
            subprocess.run(
                [
                    shutil.which("g++"),
                    "-std=c++17",
                    "-O2",
                    "-I",
                    str(repo / "eonmesh"),
                    str(repo / "tests" / "hex_fit_gradient.cpp"),
                    "-o",
                    str(prog),
                ],
                cwd=tmp,
                check=True,
            )
            subprocess.run([str(prog)], cwd=tmp, check=True)

    def test_actual_spacing_and_validation(self):
        from eonmesh import hex_fit

        d, plan, t, x, w = cylinder()
        mesh, z = t.stack(x, w, d)
        report = hex_fit.REGULAR.evaluate(mesh, hv.audit(*mesh[:2]))
        self.assertAlmostEqual(report["first_normal_mm"]["pass_pct"], 100.0)
        self.assertEqual(report["layers"], 3)
        self.assertTrue(report["layer_count_ok"])
        self.assertEqual(report["growth"]["pass_pct"], 100.0)
        self.assertEqual(report["first_edge_mm"]["n"], len(w))
        with tempfile.TemporaryDirectory() as tmp:
            for opt in [
                dict(cell=np.ones((3, 2))),
                dict(core_mm=(1.0, 0.8)),
                dict(focus_mm=0.02, soft_mm=0.05),
                dict(mean_weight=-2.0),
                dict(min_angle_deg=95.0),
                dict(min_scaled=1.01),
                dict(min_warpage=2.0),
                dict(edge_barrier=3.0),
                dict(point=np.ones((len(x), 8))),
                dict(host=np.array([2])),
            ]:
                with self.assertRaises(ValueError):
                    hex_fit.Fit(**opt).write(
                        Path(tmp) / "q", len(x), len(t.cells), np.zeros(len(t.cells))
                    )

    def test_regular_fit_constraints(self):
        from eonmesh import hex_fit, hex_optimize

        p, x, c, free = lattice(4)
        pins = np.where(free, -1, -2)
        point = np.zeros((len(x), 8))
        point[:, :3] = p
        point[:, 6] = 80.0
        fit = hex_fit.Fit(point=point, core_weight=5.0, core_mm=(0.97, 1.03))
        y, hist = hex_optimize.relocate(x, c, anchors=pins, iterations=12, fit=fit, memory=4)
        self.assertLess(np.linalg.norm(y - p), 0.001 * np.linalg.norm(x - p))
        np.testing.assert_array_equal(y[~free], x[~free])
        self.assertLess(hist[-1, 1], hist[0, 1])

    def test_short_edge_and_column_limits(self):
        from eonmesh import hex_fit, hex_optimize

        ideal, _, c, free = lattice(2)
        x = ideal.copy()
        x[free, 0] = 0.064
        pins = np.where(free, -1, -2)
        fit = hex_fit.Fit(
            min_scaled=0.51,
            min_warpage=0.65,
            min_angle_deg=41.0,
            guard_weight=5.0,
            edge_barrier=3.0,
            guard_edges_mm=(0.65, 1.31),
        )
        y, hist = hex_optimize.relocate(
            x,
            c,
            anchors=pins,
            iterations=55,
            fit=fit,
            levels=np.ones(len(c), dtype="i4"),
            feasibility=0.39,
            corner_mix=0.7,
            diagonal=0.0,
            reference_mm=0.8,
            certificate=0.005,
            memory=4,
            floor=-1.0,
        )
        np.testing.assert_array_equal(y[~free], x[~free])
        self.assertGreater(hv.audit(y, c)[:, 0].min(), 0.50)
        self.assertGreater(float(y[free, 0].min()), 0.59)
        self.assertLess(hist[-1, 1], hist[0, 1])

    def test_protect_each_size(self):
        from eonmesh import hex_fit

        v, _, c, _ = lattice(1)
        layer = np.array([0])
        window = hex_fit.REGULAR
        self.assertEqual(int(window.guard_flags(v, c, layer, np.ones(1))[0]), 0)
        t = v * np.array([0.64, 0.95, 0.95])
        flags = window.guard_flags(t, c, layer, np.array([0.64 * 0.95**2]))
        self.assertEqual(int(flags[0]), 15)
        t *= 0.6
        flags = window.guard_flags(t, c, layer, np.array([0.64 * 0.95**2 * 0.6**3]))
        self.assertEqual(int(flags[0]), (1 << 14) - 1)
        s = v.copy()
        s[:, 2] *= 0.14
        flags = window.guard_flags(s, c, np.ones(1), np.array([0.14]))
        self.assertEqual(int(flags[0]), 1 << 14)
        extended = window.guard_flags(s, c, np.ones(1), np.array([0.14]), include_wall=True)
        self.assertEqual(int(extended[0]), 31 << 14)


if __name__ == "__main__":
    unittest.main()
