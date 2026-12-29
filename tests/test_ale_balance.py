"""Exact P1 solutions and negative controls for offline ALE refinement."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import subdivide_bundle, topology
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.domains import split
from eonmesh.partition import _load
from eonmesh.schema import load_json
from tests.test_dual_lumen import two_channels

if find_spec("scipy"):
    from eonmesh import ale_balance
    from eonmesh.ale_transport import FaceBalance


@unittest.skipUnless(find_spec("scipy"), "ALE projection needs SciPy")
class AleHistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = two_channels(self.root)
        self.path = self.root / "history.npz"
        self.out = self.root / "balance"
        data = _load(self.source)
        self.p, self.t, self.r = data[:3]
        self.fluid = split(*data[:5])[0]
        self.times = np.array([0.0, 0.01, 0.03])
        self.upper = self.p[:, 1] > 0.00175
        self.v = np.zeros((3, *self.p.shape))
        self.v[:, :, 0] = np.where(self.upper, 0.3, 0.1)
        self.pr = np.tile(25 - self.p[:, 0] * np.where(self.upper, 2000, 1000), (3, 1))

    def generate(self, settings=None, **kw):
        values = dict(time_s=self.times, velocity_m_s=self.v, pressure_pa=self.pr)
        values.update(kw)
        np.savez(self.path, **values)
        record = ale_balance.export(self.source, self.path, settings or {}, self.out)
        self.assertEqual(record, ale_balance.verify(self.source, self.path, self.out))
        return record["channels"]

    def test_channels_cross_between_otherwise_valid_samples(self):
        d = np.zeros_like(self.v)
        d[1:, :, 1] = np.where(self.upper, -0.0025, 0.0025)
        with self.assertRaisesRegex(ValueError, r"ALE interval .*contact or unresolved"):
            self.generate(displacement_m=d)
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "pair budget"):
            self.generate(dict(swept_contact=dict(max_pairs=1)))
        self.assertFalse(self.out.exists())

    def test_two_speeds_nonuniform_times_and_pressure_drops(self):
        rows = self.generate(dict(viscosity_pa_s=0.01, max_relative_imbalance=1e-12))
        self.assertEqual(len(rows), 2)
        for row, speed, drop in zip(rows, (0.1, 0.3), (1.8, 3.6)):
            self.assertIsNone(row["wall"]["OSI"])
            self.assertEqual(row["wall"]["TAWSS_Pa"], 0)
            self.assertEqual(len(row["intervals"]), 2)
            for sample in row["intervals"]:
                for tag, sign in (("1", -1), ("2", 1)):
                    port = sample["patches"][tag]
                    self.assertAlmostEqual(port["outward_m3_s"], sign * speed * 1e-6, delta=1e-19)
                    self.assertAlmostEqual(port["area_end_m2"], 1e-6, delta=1e-19)
                self.assertAlmostEqual(sample["pressure_drop_end_pa"], drop)
                self.assertAlmostEqual(sample["min_swept_jacobian"], 1)
                self.assertLess(sample["max_gcl_error_m3"], 1e-22)
                self.assertEqual(sample["wall_leakage_m3_s"], 0)
        wall = meshio.read(self.out / "patches.vtu")
        self.assertFalse(wall.cell_data["OSI_defined"][0].any())
        self.assertTrue(np.isfinite(wall.cell_data["OSI"][0]).all())

    def test_local_indices_reversed_shear_and_translation(self):
        order = self.fluid.global_ids[::-1]
        shift = np.array([0.001, 0.002, -0.003])
        # u_x = +/- 4y. Half the wall has |tau| = 4 mu, half has zero.
        v = self.v[:, order].copy()
        v[:, :, 0] = np.array([1.0, -1.0, 1.0])[:, None] * 4 * self.p[order, 1]
        v += shift
        d = np.broadcast_to(shift * self.times[:, None, None], v.shape)
        rows = self.generate(
            dict(viscosity_pa_s=0.1, max_wall_leakage_m3_s=1e-18),
            global_ids=order,
            velocity_m_s=v,
            displacement_m=d,
            pressure_pa=self.pr[:, order],
        )
        for row in rows:
            self.assertAlmostEqual(row["wall"]["TAWSS_Pa"], 0.2)
            self.assertAlmostEqual(row["wall"]["OSI"], 0.5)
            self.assertAlmostEqual(row["wall"]["valid_osi_reference_area_fraction"], 0.5)
            self.assertLess(row["max_relative_imbalance"], 1e-13)

    def test_independent_drift_no_cancellation_and_typed_replay(self):
        self.v[:, :, 0] += self.p[:, 0] * np.where(self.upper, -1, 1)
        with self.assertRaisesRegex(ValueError, "channel 1 relative_imbalance"):
            self.generate(dict(max_relative_imbalance=0.005))
        self.assertFalse(self.out.exists())
        rows = self.generate()
        np.testing.assert_allclose(
            [r["intervals"][0]["imbalance_m3"] for r in rows], [1.8e-11, -1.8e-11], rtol=1e-12
        )
        with np.load(self.out / "indicators.npz") as z:
            err = z["error"]
            np.testing.assert_allclose(err[self.r == 10], 0.02)
            np.testing.assert_array_equal(err[self.r != 10], 0)
        ref = self.root / "refined"
        fields = self.out / "indicators.npz"
        cfg = dict(method="longest", refine_above=0.01)
        report = subdivide_bundle.export(self.source, cfg, ref, fields)
        self.assertEqual(report, subdivide_bundle.verify(self.source, ref, fields))
        self.assertEqual(report["flagged_cells"], int(np.count_nonzero(self.r == 10)))
        self.assertTrue(topology.audit_bundle(ref / "mesh")["strict_pass"])
        np.savez(fields, error=err.astype(np.float32))
        manifest = load_json(self.out / "balance.json")
        manifest["sha256"][fields.name] = _hash(fields)
        _write_json(self.out / "balance.json", manifest)
        with self.assertRaisesRegex(ValueError, "arrays differ"):
            ale_balance.verify(self.source, self.path, self.out)

    def test_ale_time_quadrature_and_gcl(self):
        graph = FaceBalance(self.fluid.points, self.fluid.cells, fluid_components=2)
        x = self.fluid.points
        y = 1.25 * x
        u = np.full_like(x, 0.04)
        before, after, exchange, swept, jac, when = graph.step_geometry(
            x, y, 2 * u, 0.2, initial_velocity=u
        )
        np.testing.assert_allclose(graph.net(exchange), before - after, atol=2e-23)
        np.testing.assert_allclose(graph.net(swept), after - before, atol=2e-23)
        np.testing.assert_allclose(jac, 1)
        np.testing.assert_array_equal(when, 0)
        # At the inlet the mesh motion is tangential. Integrate (1+.25t)^2 (1+t).
        face = np.flatnonzero(np.all(x[graph.face, 0] == 0, axis=1) & (graph.j < 0))
        integral = 1 + 1.5 / 2 + 0.5625 / 3 + 0.0625 / 4
        self.assertAlmostEqual(exchange[face].sum(), -2e-6 * 0.2 * 0.04 * integral, delta=1e-20)

    def test_failed_envelopes_and_bad_fields_do_not_publish(self):
        for kwargs in (
            dict(time_s=[0, 1, 1]),
            dict(global_ids=np.ones(len(self.p))),
            dict(velocity_m_s=self.v[:2]),
            dict(displacement_m=self.pr),
            dict(pressure_pa=self.pr * np.nan),
            dict(unknown=[1]),
        ):
            with self.assertRaises(ValueError):
                self.generate(**kwargs)
        for cfg in (
            dict(min_mean_ratio=1),
            dict(weights="bad"),
            dict(min_swept_jacobian=True),
            dict(viscosity_pa_s=-0.1),
            dict(max_relative_imbalance=-0.1),
        ):
            with self.assertRaises(ValueError):
                self.generate(cfg)
        v = self.v.copy()
        v[:, :, 1] = 0.001
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.generate(dict(max_wall_leakage_m3_s=0), velocity_m_s=v)
        d = np.zeros_like(self.v)
        d[1] = self.p * [-2, -2, 0]
        with self.assertRaisesRegex(ValueError, "swept"):
            self.generate(displacement_m=d)
        d[1] = self.p * [-0.2, 0, 0]
        with self.assertRaisesRegex(ValueError, "floor"):
            self.generate(dict(min_swept_jacobian=0.9), displacement_m=d)
        self.assertFalse(self.out.exists())

    def test_solver_samples_relabel_and_enforce_reference_connectivity(self):
        f = self.fluid
        order = np.arange(len(f.points))[::-1]
        folder = self.root / "result"
        folder.mkdir()
        csv = folder / "result.csv"
        csv.write_text("step,time,accepted_dt\n1,0.01,0.01\n2,0.02,0.01\n3,0.04,0.02\n")
        ids = f.global_ids[order]
        mesh = meshio.Mesh(
            f.points[order],
            [("tetra", order[f.cells])],
            point_data=dict(
                velocity=self.v[0, ids],
                pressure=self.pr[0, ids],
                mesh_displacement=np.zeros_like(f.points),
            ),
        )
        for step in range(1, 4):
            mesh.write(folder / f"result_step{step}.vtu")
        report = ale_balance.export(self.source, folder, {}, self.out)
        self.assertEqual(report, ale_balance.verify(self.source, folder, self.out))
        self.assertEqual(report["input"], "eonsim_fsi")
        self.assertAlmostEqual(report["channels"][0]["intervals"][0]["pressure_drop_end_pa"], 1.8)
        mesh.cells[0].data[0] = mesh.cells[0].data[1]
        mesh.write(folder / "result_step2.vtu")
        with self.assertRaisesRegex(ValueError, "connectivity|cover source"):
            ale_balance.verify(self.source, folder, self.out)
        csv.write_text("step,time,accepted_dt\n1,0.01,0.01\n3,0.02,0.01\n")
        with self.assertRaisesRegex(ValueError, "sequence"):
            ale_balance.verify(self.source, folder, self.out)
