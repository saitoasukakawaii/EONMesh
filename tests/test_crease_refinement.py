"""Synchronized Tet4 bisection and nested FSI load transfer at sharp fluid walls."""

import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from eonmesh import crease_refinement, crease_transfer, mortar, subdivide_bundle, topology
from eonmesh import workbench_tools as tools
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.schema import load_json
from eonmesh.viewer import EXAMPLES, run
from tests.test_dual_lumen import two_channels


class CreaseTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.src = two_channels(self.root)
        self.out = self.root / "refined"
        self.fields = self.root / "data-fields.npz"
        self.cfg = dict(
            load_json(EXAMPLES / "crease-refine.json"), side="convex", max_edge_m=0.00035
        )
        self.old = _load(self.src)
        p, _, _, a, tags, _ = self.old
        self.wall = a.faces[tags == 3]
        x = p[np.unique(self.wall)]
        self.u = np.stack((np.sin(1e3 * x) * 1e-6, x * 0.005, np.zeros_like(x)))
        n = np.cross(
            p[self.wall[:, 1]] - p[self.wall[:, 0]], p[self.wall[:, 2]] - p[self.wall[:, 0]]
        )
        n /= np.linalg.norm(n, axis=1)[:, None]
        self.h = np.stack(
            (n * 11250, 123 * np.sin(p[self.wall].mean(axis=1) * 1500), np.zeros_like(n))
        )

    def test_refine_ports_fixed_and_preserve_both_traces(self):
        p, t, r, a, tags, _ = self.old
        np.savez(
            self.fields,
            nodal=p * 2 + 1,
            cell_density=r,
            wall_displacement_m=self.u,
            wall_traction_Pa=self.h,
        )
        d = subdivide_bundle.export(self.src, self.cfg, self.out, self.fields)
        self.assertEqual(d, subdivide_bundle.verify(self.src, self.out, self.fields))
        self.assertGreater(len(d["stages"]), 1)
        self.assertLess(d["wall"]["max_oriented_area_error"], 2e-12)
        self.assertEqual(d["remaining_above_target"], 0)
        for name in ("nodal", "cell_density"):
            errors = d[name + "_component_error"]
            self.assertEqual(set(errors), {"0", "1", "2"})
            self.assertLess(max(errors.values()), 1e-12)
        self.assertLessEqual(d["wall"]["selected_max_m"], self.cfg["max_edge_m"])
        self.assertGreater(d["wall"]["protected_edges"], 0)
        self.assertTrue(topology.audit_bundle(self.out / "mesh")["strict_pass"])
        x, c, s, b, codes, _ = _load(self.out / "mesh")
        np.testing.assert_array_equal(x[: len(p)], p)

        def protected(analysis, values):
            return {
                (tuple(sorted(f)), int(tag))
                for f, tag in zip(analysis.faces, values, strict=True)
                if tag != 3
            }

        self.assertEqual(protected(a, tags), protected(b, codes))
        with np.load(self.out / "lineage.npz") as z:
            saved = dict(z)
        new = b.faces[codes == 3]
        self.assertEqual(len(new), len(self.wall) + 2 * d["wall"]["added_nodes"])
        for region in (10, 20):
            self.assertTrue(np.isin(np.unique(new), c[s == region]).all())
        np.testing.assert_array_equal(saved["cell_density"], r[saved["cell_parent"]])
        np.testing.assert_allclose(saved["nodal"], x * 2 + 1)
        np.testing.assert_allclose(
            saved["wall_displacement_m"][1], x[np.unique(new)] * 0.005, atol=1.0e-18
        )
        self.assertTrue((saved["wall_weights"].sum(axis=1) == 1).all())
        self.assertEqual(set(saved["wall_channels"]), {1, 2})
        for frame in d["wall_transfer"]:
            self.assertEqual(set(frame), {"1", "2"})
            self.assertLess(max(v["max_relative"] for v in frame.values()), 1.0e-12)
        self.assertEqual(d["wall_transfer"][2]["1"]["work_residual_J"], 0.0)
        # A changed force with a recomputed digest must still fail semantic replay.
        saved["source_reaction_N"][0, 0, 0] += 1.0e-6
        np.savez_compressed(self.out / "lineage.npz", **saved)
        d["lineage_sha256"] = _hash(self.out / "lineage.npz")
        _write_json(self.out / "refinement.json", d)
        with self.assertRaisesRegex(ValueError, "lineage or transferred fields"):
            subdivide_bundle.verify(self.src, self.out, self.fields)

    @unittest.skipUnless(find_spec("scipy") and find_spec("igl"), "requires mortar integration")
    def test_compare_against_independent_nonmatching_mortar(self):
        np.savez(self.fields, wall_displacement_m=self.u, wall_traction_Pa=self.h)
        refined, z, _ = subdivide_bundle._compute(self.src, self.cfg, self.fields)
        p, _, _, _, tags, _ = self.old
        x, _, _, b, codes = refined
        old, fi = np.unique(self.wall, return_inverse=True)
        new, fj = np.unique(b.faces[codes == 3], return_inverse=True)
        # Original outward triangles belong to the fluid. Reverse the solid trace.
        op = mortar.assemble(x[new], fj.reshape(-1, 3), p[old], fi.reshape(-1, 3)[:, ::-1])
        parents = np.searchsorted(np.flatnonzero(tags == 3), z["wall_parent"])
        force = op.nodal_forces(self.h[:, parents])
        v, reaction, _ = op.apply(self.u, force)
        np.testing.assert_allclose(z["wall_force_N"], force, atol=1e-17)
        np.testing.assert_allclose(z["wall_displacement_m"], v, atol=1e-17)
        np.testing.assert_allclose(z["source_reaction_N"], reaction, atol=1e-16)

    def test_invalid_settings_unattainable_limits_and_missing_data(self):
        for extra in (
            dict(side="out"),
            dict(rings=True),
            dict(angle_deg=180),
            dict(max_edge_m=0),
            dict(max_batches=0),
            dict(regions=[10]),
            dict(min_mean_ratio=-1),
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                crease_refinement.settings(dict(self.cfg, **extra))
        for extra in (
            dict(max_batches=1),
            dict(max_cells=len(self.old[1])),
            dict(side="concave"),
            dict(min_mean_ratio=0.99),
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                subdivide_bundle.export(self.src, dict(self.cfg, **extra), self.out)
            self.assertFalse(self.out.exists())
        for inputs in (
            dict(error=np.ones(len(self.old[1]))),
            dict(wall_displacement_m=self.u),
            dict(wall_displacement_m=self.u[0], wall_traction_Pa=self.h),
            dict(wall_displacement_m=self.u, wall_traction_Pa=self.h[:, :-1]),
            dict(wall_displacement_m=np.full_like(self.u, np.nan), wall_traction_Pa=self.h),
        ):
            np.savez(self.fields, **inputs)
            with self.assertRaises(ValueError):
                subdivide_bundle.export(self.src, dict(self.cfg, rings=0), self.out, self.fields)
            self.assertFalse(self.out.exists())

    def test_identity_and_wrong_edge_ancestry(self):
        cfg = dict(self.cfg, max_edge_m=0.1)
        np.savez(self.fields, wall_displacement_m=self.u[0], wall_traction_Pa=self.h[0])
        row = subdivide_bundle.export(self.src, cfg, self.out, self.fields)
        self.assertEqual(row["stages"], [])
        with np.load(self.out / "lineage.npz") as z:
            np.testing.assert_array_equal(z["wall_displacement_m"], self.u[0])
            np.testing.assert_allclose(z["wall_force_N"], -z["source_reaction_N"])
        with self.assertRaisesRegex(ValueError, "ancestry"):
            crease_transfer._operator(np.arange(3), np.arange(4), 3, np.array([[0, 0, 3, 3]]))

    @unittest.skipUnless(
        all(find_spec(k) for k in ("tetgen", "scipy", "igl")), "requires surface meshing"
    )
    def test_workbench_prepares_the_new_locked_interface(self):
        data = run((EXAMPLES / "branch-fsi.json").read_text())
        options = load_json(EXAMPLES / "quad-ridge.json")
        options["refill"]["tip_angles_deg"] = [41.6]
        options["refill"]["min_layer_quality"] = 0.02
        controls = load_json(EXAMPLES / "crease-refine.json")
        result = tools.process(
            data, "quad-layers", json.dumps(options), True, wall_refinement=controls
        )
        pre, d, fe = (
            result["reports"][key] for key in ("subdivide-tet", "quad-layers", "mixed-fe")
        )
        self.assertGreater(pre["wall"]["added_nodes"], 0)
        self.assertEqual(d["source_manifest_sha256"], pre["output_manifest_sha256"])
        self.assertEqual(d["spacing"]["passing_faces"], pre["wall"]["target_triangles"])
        self.assertGreaterEqual(d["min_companion_ratio"], 0.02)
        self.assertEqual(fe["unresolved_quadrature"], 0)
        self.assertLess(fe["flux_error"], 1.0e-9)
        with ZipFile(io.BytesIO(result["zip"])) as archive:
            self.assertIn("subdivide-tet/lineage.npz", archive.namelist())
            self.assertIn("quad-layers/mixed/volume.vtu", archive.namelist())
            self.assertIn("mixed-fe/operators.npz", archive.namelist())
