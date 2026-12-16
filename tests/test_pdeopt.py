"""Mock transport tests: independent geometry checks, not EONSim numerical validation."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh.bundle import build, check
from eonmesh.config import load_json
from eonmesh.pdeopt import _invoke, _quality, settings, verify_geometry
from eonmesh.quality import analyze

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PDEOptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.recipe = self.root / "input.json"
        self.out = self.root / "mesh"
        cfg = load_json(EXAMPLES / "pde-fsi.json")
        cfg["geometry"].update(sectors=8, radial_layers=2, axial_size=5)
        self.recipe.write_text(json.dumps(cfg))

    @staticmethod
    def fake(cmd, timeout, *, corrupt=False, wrong_ranks=False):
        ranks = int(cmd[2]) if cmd[1] == "-n" else 1
        if ranks > 1:
            cmd = cmd[3:]
        args = dict(zip(cmd[1::2], cmd[2::2]))
        src, out = Path(args["--input"]), Path(args["--output"])
        shutil.copyfile(src, out)
        m = meshio.read(out)
        cells = m.get_cells_type("tetra")
        regions = m.get_cell_data("gmsh:physical", "tetra")
        a = analyze(m.points, cells, regions)
        record = {"protocol": 1, "method": args["--method"], "status": "stationary",
                  "accepted_steps": 0, "rejected_steps": 0, "linear_iterations": 0,
                  "nonlinear_iterations": 0, "before": _quality(a), "after": _quality(a)}
        if ranks > 1:
            assert "--partition-dir" in args
            record["ranks"] = 1 if wrong_ranks else ranks
        if corrupt:
            record["after"]["minimum"] *= .5
        Path(args["--report"]).write_text(json.dumps(record))
        return ""

    def test_fixed_interface_and_bundle_roundtrip(self):
        with patch("eonmesh.pdeopt._backend", return_value=(Path("/fake/eonsim-meshopt"), "a"*64)), \
             patch("eonmesh.pdeopt._invoke", side_effect=self.fake) as invoke:
            report = build(self.recipe, self.out)
        self.assertEqual(invoke.call_count, 2)
        self.assertEqual(check(self.out), report)
        audit = load_json(self.out / "meshopt.json")
        self.assertEqual(audit["before"], audit["after"])
        self.assertEqual(set(audit["domains"]), {"fluid", "solid"})
        self.assertTrue((self.out / "meshopt_before.vtu").is_file())

    def test_forged_report_rejected_without_publication(self):
        with patch("eonmesh.pdeopt._backend", return_value=(Path("/fake/eonsim-meshopt"), "a"*64)), \
             patch("eonmesh.pdeopt._invoke", side_effect=lambda cmd, t: self.fake(cmd, t, corrupt=True)):
            with self.assertRaisesRegex(ValueError, "disagrees"):
                build(self.recipe, self.out)
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(os.environ.get("EONSIM_MESHOPT"), "requires real EONSim meshopt binary")
    def test_real_backend_bundle(self):
        report = build(self.recipe, self.out)
        self.assertEqual(check(self.out), report)
        self.assertEqual(set(load_json(self.out / "meshopt.json")["domains"]), {"fluid", "solid"})

    def test_parallel_launcher_and_receipt(self):
        cfg = load_json(self.recipe)
        cfg["meshopt"]["ranks"] = 2
        self.recipe.write_text(json.dumps(cfg))
        with patch("eonmesh.pdeopt._backend", return_value=(Path("/fake/eonsim-meshopt"), "a"*64)), \
             patch("eonmesh.pdeopt._launcher", return_value=Path("/fake/mpiexec")), \
             patch("eonmesh.pdeopt._invoke", side_effect=self.fake) as invoke:
            report = build(self.recipe, self.out)
        self.assertEqual(invoke.call_count, 2)
        for call in invoke.call_args_list:
            self.assertEqual(call.args[0][:4], [str(Path("/fake/mpiexec")), "-n", "2",
                                                str(Path("/fake/eonsim-meshopt"))])
        self.assertEqual(check(self.out), report)
        audit = load_json(self.out / "meshopt.json")
        self.assertEqual(audit["settings"]["ranks"], 2)
        self.assertTrue(all(r["ranks"] == 2 for r in audit["domains"].values()))

    def test_wrong_parallel_rank_receipt_rejected(self):
        cfg = load_json(self.recipe)
        cfg["meshopt"]["ranks"] = 2
        self.recipe.write_text(json.dumps(cfg))
        with patch("eonmesh.pdeopt._backend", return_value=(Path("/fake/eonsim-meshopt"), "a"*64)), \
             patch("eonmesh.pdeopt._launcher", return_value=Path("/fake/mpiexec")), \
             patch("eonmesh.pdeopt._invoke", side_effect=lambda c, t: self.fake(c, t, wrong_ranks=True)):
            with self.assertRaisesRegex(ValueError, "rank count mismatch"):
                build(self.recipe, self.out)
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(os.environ.get("EONSIM_MESHOPT") and os.environ.get("EONSIM_MPIEXEC"),
                         "requires real EONSim backend and matching MPI launcher")
    def test_real_backend_mpi_bundle(self):
        serial = build(self.recipe, self.out)
        cfg = load_json(self.recipe)
        cfg["meshopt"]["ranks"] = 2
        self.recipe.write_text(json.dumps(cfg))
        parallel = self.root / "mpi-mesh"
        report = build(self.recipe, parallel)
        self.assertEqual(check(parallel), report)
        a = load_json(self.out / "meshopt.json")
        b = load_json(parallel / "meshopt.json")
        self.assertEqual(b["settings"]["ranks"], 2)
        for name in a["domains"]:
            self.assertEqual(b["domains"][name]["ranks"], 2)
            for field in ("minimum", "mean", "volume", "min_volume"):
                self.assertTrue(np.isclose(a["domains"][name]["after"][field],
                                           b["domains"][name]["after"][field],
                                           rtol=1e-8, atol=1e-14))
        self.assertEqual(serial["tetrahedra"], report["tetrahedra"])

    def test_backend_timeout(self):
        with self.assertRaisesRegex(ValueError, "timed out"):
            _invoke([sys.executable, "-c", "import time; time.sleep(10)"], .1)

    def test_target_controls(self):
        self.assertTrue(settings({"method":"tmop-tet4", "metric":[1,2,3], "matrix_free":True})["matrix_free"])
        self.assertEqual(settings({"method":"mmpde", "metric":[1,2,3]})["metric"], [1,2,3])
        with self.assertRaises(ValueError):
            settings({"method":"winslow", "matrix_free":True})

    def test_reject_invalid_controls(self):
        for cfg in ({"method":"bad"}, {"method":"laplace","iterations":True},
                    {"method":"laplace","executable":"/tmp/evil"},
                    {"method":"metric-graph","metric":[1,0,1]},
                    {"method":"laplace","ranks":True}, {"method":"laplace","ranks":0},
                    {"method":"laplace","ranks":65}, {"method":"laplace","launcher":"arbitrary"}):
            with self.assertRaises(ValueError):
                settings(cfg)

    def test_fixed_boundary_movement_rejected(self):
        old = np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])
        new = old.copy()
        new[1,0] += .01
        with self.assertRaisesRegex(ValueError, "moved exterior"):
            verify_geometry(old, new, np.array([[0,1,2,3]]), np.array([10]),
                            settings({"method":"laplace"}), 0)
