import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh.bundle import _hash, build
from eonmesh.conservative_projection import export, project
from eonmesh.projection_audit import audit, verify_export
from eonmesh.quality import analyze
from tests.test_conservative_projection import P, T, U


@unittest.skipUnless(find_spec("scipy"), "requires SciPy common-refinement geometry")
class ProjectionAuditTests(unittest.TestCase):
    def test_nonnested_p1_weak_replay_without_solver(self):
        values = np.column_stack((P[:, 0] * P[:, 1] - P[:, 2],
                                  1e-12 * (1.0 + P[:, 1]), np.zeros(len(P))))
        projected, _ = project(P, T, P, U, values)
        with patch("scipy.sparse.linalg.spsolve", side_effect=AssertionError("no solve")):
            evidence = audit(P, T, P, U, values, projected)
        self.assertLess(max(evidence["component_max_normalized_weak_residual"]), 1e-11)
        self.assertEqual(evidence["component_max_normalized_weak_residual"][2], 0.0)
        self.assertLess(max(evidence["component_relative_integral_error"]), 1e-11)

    def test_small_component_zero_integral_tamper_rejected(self):
        values = np.column_stack((np.full(len(P), 1e8), np.full(len(P), 1e-12)))
        projected, _ = project(P, T, P, U, values)
        tv = analyze(P, U, np.full(len(U), 10)).volumes
        weights = np.bincount(U.ravel(), weights=np.repeat(tv / 4, 4), minlength=len(P))
        forged = projected.copy()
        forged[0, 1] += 1e-13
        forged[1, 1] -= 1e-13 * weights[0] / weights[1]
        self.assertAlmostEqual(weights @ forged[:, 1], weights @ projected[:, 1], places=24)
        with self.assertRaisesRegex(ValueError, "weak residual"):
            audit(P, T, P, U, values, forged)

    def test_p0_cellwise_replay_rejects_zero_integral_forgery(self):
        values = np.arange(len(T), dtype=float) - 2
        projected, _ = project(P, T, P, U, values, {"degree": 0})
        evidence = audit(P, T, P, U, values, projected, {"degree": 0})
        self.assertLess(evidence["component_max_normalized_weak_residual"][0], 1e-11)
        forged = projected.copy()
        forged[0] += 0.25
        forged[1] -= 0.25
        with self.assertRaisesRegex(ValueError, "weak residual"):
            audit(P, T, P, U, values, forged, {"degree": 0})

    def test_invalid_and_mismatched_fields_rejected(self):
        with self.assertRaisesRegex(ValueError, "real scalar"):
            audit(P, T, P, U, np.ones(len(P), dtype=complex), np.ones(len(P)))
        with self.assertRaisesRegex(ValueError, "component count"):
            audit(P, T, P, U, np.ones(len(P)), np.ones((len(P), 2)))

    def test_export_identity_and_rehashed_output_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, cells in (("source", T), ("target", U)):
                r = np.full(len(cells), 10)
                a = analyze(P, cells, r)
                np.savez(root / (label + ".npz"), format=np.array(1), points=P, cells=cells,
                         regions=r, exterior_faces=a.faces, exterior_tags=np.full(len(a.faces), 3))
                recipe = root / (label + ".json")
                recipe.write_text(json.dumps({"version": 1, "units": "m", "geometry":
                                  {"type": "tet_mesh", "path": label + ".npz"}}))
                build(recipe, root / label)
            field = root / "source.vtu"
            meshio.write_points_cells(field, P, [("tetra", T)], point_data={"u": P[:, 0] + 1})
            out = root / "projected"
            export(root / "source", root / "target", field, out, {})
            args = (root / "source", root / "target", field, out)
            self.assertLess(verify_export(*args)["component_max_normalized_weak_residual"][0], 1e-11)
            with self.assertRaisesRegex(ValueError, "identity"):
                verify_export(*args, {"degree": 0})
            mesh = meshio.read(out / "projection.vtu")
            mesh.point_data["u"][0] += 0.25
            meshio.write(out / "projection.vtu", mesh)
            with self.assertRaisesRegex(ValueError, "identity"):
                verify_export(*args)
            receipt = json.loads((out / "projection.json").read_text())
            receipt["projection_sha256"] = _hash(out / "projection.vtu")
            (out / "projection.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "weak residual"):
                verify_export(*args)
