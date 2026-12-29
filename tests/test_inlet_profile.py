"""Planar P1 inlet normalization and cycle replay on conforming fluid traces."""

import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import fsi_study
from eonmesh import inlet_profile as inlet
from eonmesh.bundle import build
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.domains import split
from eonmesh.partition import _load
from eonmesh.schema import load_json
from tests.test_dual_lumen import two_channels

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SURFACE = find_spec("scipy") and find_spec("igl")


class Waveform(unittest.TestCase):
    def test_closure_and_invalid_samples(self):
        cfg = dict(profile="poisson", period=1.0, samples=[[0.0, 1.0, -1.0], [0.5, 2.0, 0.0]])
        self.assertEqual(inlet.settings(cfg)["samples"][-1], [1.0, 1.0, -1.0])
        for samples in (
            [],
            [[0.0, 1.0]],
            [[0.2, 1.0], [1.0, 1.0]],
            [[0.0, 1.0], [0.5, 2.0], [1.0, 2.0]],
            [[0.0, 0.0, 0.0], [0.25, 1.0, -1.0], [1.0, 2.0, -2.0]],
            [[0.0, 1.0], [0.2, 2.0, 3.0]],
            [[0.0, 1.0], [0.5, False]],
            [[0.0, 1.0], [0.0, 2.0]],
            [[0.0, 1.0], [0.25, np.nan]],
            [[0.0, 0.0], [1.2, 2.0]],
        ):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                inlet.settings(dict(cfg, samples=samples))
        with self.assertRaisesRegex(ValueError, "ramp"):
            fsi_study._poisson_inlet(dict(inlet=dict(tag=1, flow_rate=cfg, ramp_time=0.2)))


@unittest.skipUnless(SURFACE, "requires SciPy and libigl")
class PoissonInlet(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.p = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]]
        )
        self.f = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])

    def test_one_interior_hat_on_rotated_scaled_square(self):
        rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, -0.8, 0.6]])
        for scale in (1.0, 2.0**-10, 2.0**10):
            x = self.p @ rotation * scale + [0.125, -0.25, 0.5]
            unit, rim, info = inlet._shape(x, self.f)
            np.testing.assert_array_equal(rim, np.arange(4))
            np.testing.assert_array_equal(unit[rim], 0.0)
            # The only free hat integrates to A/3.
            np.testing.assert_allclose(unit[4] * scale**2, -3 * rotation[2], atol=1e-11)
            self.assertAlmostEqual(info["area_m2"] / scale**2, 1.0)
            reverse = inlet._shape(x, self.f[:, ::-1])[0]
            np.testing.assert_allclose(reverse * scale**2, -unit * scale**2, atol=1e-12)

    def test_reject_curved_disconnected_or_rim_only_ports(self):
        with self.assertRaisesRegex(ValueError, "interior"):
            inlet._shape(self.p[:4], np.array([[0, 1, 2], [0, 2, 3]]))
        bad = self.p.copy()
        bad[4, 2] = 0.01
        with self.assertRaisesRegex(ValueError, "oriented plane"):
            inlet._shape(bad, self.f)
        with self.assertRaisesRegex(ValueError, "edge-connected"):
            inlet._shape(np.vstack([self.p, self.p + 2]), np.vstack([self.f, self.f + 5]))

    def test_independent_signs_and_serialized_table(self):
        source = two_channels(self.root)
        raw = load_json(EXAMPLES / "inlet-dual.json")
        data, table, info, view = inlet.prepare(source, raw)
        self.assertEqual(data["flow_rate"]["samples"][2], [0.02, 0.0])
        lines = table.decode().splitlines()
        header = lines[0].split()
        self.assertEqual(header[:4], ["EON_NODAL_INLET_V1", "SI", "LPS", "1"])
        n, nf, phases = map(int, header[4:])
        self.assertEqual((n, nf, phases), (18, 16, 4))
        self.assertEqual(len(lines), 2 + n + nf)
        meta = np.fromstring(lines[1], sep=" ")
        np.testing.assert_allclose(meta, [0.04, 2e-6, -6e-10, 0.0, 0.01, 0.02, 0.03], atol=0)
        rows = np.loadtxt(lines[2 : 2 + n]).reshape(n, phases + 1, 3)
        tri = np.loadtxt(lines[2 + n :], dtype=int)
        np.testing.assert_array_equal(rows[:, 0], view.points)
        np.testing.assert_array_equal(tri, view.cells[0].data)
        np.testing.assert_array_equal(rows[view.point_data["rim"] == 1, 1:], 0.0)
        areas = (
            np.cross(
                rows[tri[:, 1], 0] - rows[tri[:, 0], 0], rows[tri[:, 2], 0] - rows[tri[:, 0], 0]
            )
            / 2
        )
        # Classify by physical coordinates, independently of the generated labels.
        for k, side in enumerate([True, False], 1):
            mask = (rows[tri, 0, 1].mean(axis=1) < 0.00175) == side
            rate = -np.einsum("ik,itk->t", areas[mask], rows[tri[mask], 1:].mean(axis=1))
            np.testing.assert_allclose(rate, np.asarray(raw["samples"])[:-1, k], rtol=1e-13, atol=0)
            self.assertEqual(info["channels"][k - 1]["free_nodes"], 1)
        with self.assertRaisesRegex(ValueError, "per declared channel"):
            inlet.prepare(source, load_json(EXAMPLES / "inlet-poisson.json"))

    def test_field_tamper_even_if_net_flux_matches(self):
        source = two_channels(self.root)
        raw = load_json(EXAMPLES / "inlet-dual.json")
        _, _, info, view = inlet.prepare(source, raw)
        fluid = split(*_load(source)[:5])[0]
        audit = inlet.TraceAudit(fluid, view, info["settings"])
        d = np.zeros_like(fluid.points)
        values = d.copy()
        values[audit.ids] = audit.unit * np.where(audit.channels[:, None] == 1, 3e-8, -3e-8)
        fields = dict(velocity=values, mesh_displacement=d)
        audit.measure(0.02, fields)
        audit.measure(0.06, fields)
        with self.assertRaisesRegex(ValueError, "channel 1"):
            audit.measure(0.02, dict(fields, velocity=-values))
        d[audit.ids[0], 1] = 1.0e-8
        with self.assertRaisesRegex(ValueError, "moving"):
            audit.measure(0.02, fields)

    def test_profile_replay_and_rehashed_table(self):
        source, out = self.root / "mesh", self.root / "output"
        build(EXAMPLES / "regrid-tube.json", source)
        raw = load_json(EXAMPLES / "inlet-poisson.json")
        report = inlet.export(source, raw, out)
        self.assertEqual(inlet.verify(source, out), report)
        path = out / inlet.TABLE
        path.write_bytes(path.read_bytes().replace(b"LPS", b"RAS"))
        report["sha256"][inlet.TABLE] = _hash(path)
        _write_json(out / inlet.RECEIPT, report)
        with self.assertRaisesRegex(ValueError, "view differs"):
            inlet.verify(source, out)

    @unittest.skipUnless(os.environ.get("EONMESH_STUDY_SOLVER"), "requires EONSim")
    def test_solved_levels_rebuild_tables_and_check_velocity(self):
        spec = load_json(EXAMPLES / "fsi-study.json")
        spec["families"] = {"core": [2, 3, 4]}
        raw = load_json(EXAMPLES / "inlet-poisson.json")
        spec["case"]["fsi"]["inlet"] = dict(tag=1, flow_rate=raw)
        path, dest = self.root / "plan.json", self.root / "study"
        _write_json(path, spec)
        solver = os.environ["EONMESH_STUDY_SOLVER"]
        output = fsi_study.run(path, dest, solver)
        self.assertEqual(fsi_study.verify(dest), output)
        report = load_json(dest / "runs.json")
        levels = list(report["runs"])
        self.assertEqual(len({report["runs"][k]["sha256"][inlet.TABLE] for k in levels}), 3)
        run = dest / levels[0]
        series = load_json(run / "cycle.json")
        self.assertTrue(any(row["inlet"][0]["measured_m3_s"] < 0 for row in series))
        checked = self.root / "checked"
        record = inlet.export(run / "mesh", raw, checked, results=run)
        self.assertEqual(len(record["history"]["samples"]), 16)
        self.assertEqual(record, inlet.verify(run / "mesh", checked, results=run))
        table = run / inlet.TABLE
        table.write_bytes(table.read_bytes() + b" ")
        report["runs"][levels[0]]["sha256"][inlet.TABLE] = _hash(table)
        _write_json(dest / "runs.json", report)
        with self.assertRaisesRegex(ValueError, "table differs"):
            fsi_study.verify(dest)

    def test_mpi_copy_disagreement_and_missing_endpoints(self):
        source = two_channels(self.root)
        cfg = load_json(EXAMPLES / "inlet-dual.json")
        _, _, info, view = inlet.prepare(source, cfg)
        folder = self.root / "results"
        folder.mkdir()
        fluid = split(*_load(source)[:5])[0]
        p, tet = fluid.points, fluid.cells
        n = len(p)
        (folder / "result.csv").write_text("step,time,accepted_dt\n1,0.04,0.04\n")
        index = folder / "result_step1.pvtu"
        index.write_text(
            '<VTKFile type="PUnstructuredGrid"><PUnstructuredGrid>'
            + "".join(f'<Piece Source="result_step1_rank{k}.vtu"/>' for k in range(2))
            + "</PUnstructuredGrid></VTKFile>"
        )
        for rank in range(2):
            ids = np.arange(rank, len(tet), 2)
            meshio.write_points_cells(
                folder / f"result_step1_rank{rank}.vtu",
                p,
                [("tetra", tet[ids])],
                point_data=dict(
                    mesh_node_id=np.arange(n),
                    owner=np.arange(n) % 2,
                    velocity=np.zeros_like(p),
                    mesh_displacement=np.zeros_like(p),
                    pressure=np.zeros(n),
                ),
                cell_data=dict(mesh_element_id=[ids], physical_tag=[np.full(len(ids), 10)]),
            )
        h = inlet._history(source, folder, view, info["settings"])
        self.assertEqual(h["ranks"], 2)
        self.assertEqual(len(h["sha256"]), 4)
        path = folder / "result_step1_rank1.vtu"
        mesh = meshio.read(path)
        mesh.point_data["velocity"][0, 1] = 1.0
        mesh.write(path)
        with self.assertRaisesRegex(ValueError, "inconsistent MPI"):
            inlet._history(source, folder, view, info["settings"])
        _write_json(folder / "case.json", dict(fsi=dict(steps=2)))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            inlet._history(source, folder, view, info["settings"])
