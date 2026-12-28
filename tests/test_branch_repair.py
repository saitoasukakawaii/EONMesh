"""Actual branch folds, opposing lumen walls, tagged caps and offline replay."""
import json
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh.bundle import _hash, build, check
from eonmesh.config import load_json
from eonmesh.layer_branch import repair
from eonmesh.layer_thickness import settings
from eonmesh.surface_prep import prepare

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _pinch():
    # Three six-sided rings, with opposing midpoint vertices just 0.6 apart.
    points, faces = [], []
    for z in (0., 4., 8.):
        h = .3 if z == 4. else 2.
        points.extend([(-4., -2., z), (0., -h, z), (4., -2., z),
                       (4., 2., z), (0., h, z), (-4., 2., z)])
    for start in (0, 6):
        for i in range(6):
            a, b = start+i, start+(i+1) % 6
            faces.extend([(a, b, a+6), (b, b+6, a+6)])
    cap = np.array([[0, 1, 5], [1, 4, 5], [1, 2, 4], [2, 3, 4]])
    return (np.array(points), np.vstack((faces, cap[:, ::-1], cap+12)),
            np.repeat([3, 1, 101], [24, 4, 4]))


def _branch():
    cfg = load_json(EXAMPLES / "branch-fsi.json")
    cfg["geometry"]["path"] = str(EXAMPLES / "branch.obj")
    cfg["geometry"]["boundary_layer"] = dict(thickness=.5, layers=2, branch_repair={})
    return cfg


class BranchRepairTests(unittest.TestCase):
    def test_balance_worst_normals_and_preserve_acceptable_nodes(self):
        from eonmesh.layer_branch import _balance

        # At node zero the angular bisector is 30 degrees from each normal.
        normals = np.array([[1.,0,0],[.5,np.sqrt(.75),0.]])
        local = np.array([[0,1,2],[0,3,4]])
        directions = normals[[0,0,0,1,1]].copy()
        changed = _balance(directions, local, normals, np.zeros_like(directions), 40)
        np.testing.assert_array_equal(changed, [True,False,False,False,False])
        np.testing.assert_allclose(directions[0], [np.sqrt(.75),.5,0.])
        with self.assertRaisesRegex(ValueError, "balance_above_deg"):
            settings(dict(thickness=.5, layers=2, branch_repair={"balance_above_deg": 91}))

    def test_validation(self):
        base = dict(thickness=.5, layers=2, branch_repair={})
        self.assertEqual(settings(base)[1], 1.5)
        for invalid in (None, {"min_cosine": 0}, {"min_cosine": 1}, {"min_fraction": 2},
                        {"max_retries": True}, {"shrink_factor": 1}, {"typo": .1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                settings({**base, "branch_repair": invalid})
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            settings({**base, "feedback_guard": {}})

    @unittest.skipUnless(find_spec("igl"), "requires CGAL")
    def test_contact_repair_bound_and_pair_replay(self):
        source = _pinch()
        cfg = dict(thickness=.35, layers=2, branch_repair={})
        out = repair(*source, cfg, .001)
        self.assertEqual(out.report["operations"][0]["kind"], "contact")
        self.assertLess(out.thickness.min(), .35)
        self.assertEqual(out.thickness.max(), .35)
        self.assertLess(out.inner[7, 1], out.inner[10, 1])
        np.testing.assert_array_equal(repair(*source, cfg, .001, replay=out.report).inner, out.inner)
        wrong = deepcopy(out.report)
        wrong["operations"][0]["triangles"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "not a collision"):
            repair(*source, cfg, .001, replay=wrong)
        with self.assertRaisesRegex(ValueError, "minimum thickness fraction"):
            repair(*source, {**cfg, "branch_repair": {"min_fraction": 1}}, .001)
        capped = repair(*source, {**cfg, "clearance_guard": {}}, .001)
        self.assertGreater(capped.report["clearance_guard"]["reduced_nodes"], 0)
        self.assertLessEqual(capped.thickness.min(), .27+1e-12)
        self.assertEqual(capped.report["retries"], 0)

    @unittest.skipUnless(find_spec("igl"), "requires CGAL")
    def test_junction_projection_port_planes_and_retry_budget(self):
        g = _branch()["geometry"]
        p, f, t = prepare(Path(g["path"]), g["ports"])
        policy = g["boundary_layer"]
        policy["branch_repair"] = {"max_retries": 0}
        with self.assertRaisesRegex(ValueError, "retry budget"):
            repair(p, f, t, policy, .001)
        policy["branch_repair"] = {"min_cosine": .42}
        solved = repair(p, f, t, policy, .001)
        self.assertGreater(solved.report["corrected_directions"], 0)
        self.assertGreaterEqual(solved.report["min_incident_cosine"], .42)
        self.assertEqual(solved.report["locked_port_planes"], 3)
        for tag in (1, 101, 102):
            cap = np.unique(f[t == tag])
            normal = np.linalg.svd(p[cap]-p[cap].mean(axis=0))[2][-1]
            np.testing.assert_allclose((solved.inner[cap]-p[cap]) @ normal, 0., atol=1e-10)

    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl") and find_spec("scipy"),
                         "requires TetGen, CGAL and SciPy")
    def test_sized_ports_follow_the_rim_in_both_replays(self):
        for guard, thickness in (("feedback_guard", .12), ("branch_repair", .5)):
            with self.subTest(guard=guard), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                recipe, out = root / "recipe.json", root / "mesh"
                cfg = _branch()
                g = cfg["geometry"]
                g["port_sizing"] = {"sizes": {"1": .48, "101": .43, "102": .43}}
                g["boundary_layer"] = {"thickness": thickness, "layers": 2, guard: {}}
                recipe.write_text(json.dumps(cfg))
                result = build(recipe, out)
                self.assertEqual(result, check(out))
                audit = load_json(out / "prisms.json")["prescribed_layer_thickness"]
                self.assertTrue(audit["source_port_tags_verified"])
                with np.load(out / "fluid_prisms.npz", allow_pickle=False) as stored:
                    self.assertGreater(len(stored["feedback_points"]), audit["wall_nodes"])

    @unittest.skipUnless(find_spec("tetgen") and find_spec("igl"), "requires TetGen and CGAL")
    def test_real_branch_bundle_and_tampered_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe, out = root / "recipe.json", root / "mesh"
            recipe.write_text(json.dumps(_branch()))
            result = build(recipe, out)
            with patch("eonmesh.surface._tetgen", side_effect=AssertionError("mesher rerun")):
                self.assertEqual(result, check(out))
            report = load_json(out / "prisms.json")
            self.assertGreater(report["min_wedge_jacobian_m3"], 0.)
            audit = report["prescribed_layer_thickness"]
            self.assertTrue(audit["original_fill_audit"]["original_fill_verified"])
            self.assertTrue(audit["source_port_tags_verified"])
            self.assertTrue(audit["branch_replay"]["final_stack_verified"])
            self.assertTrue(audit["swept_shell_audit"]["actual_wedge_faces_verified"])
            self.assertTrue(audit["automatic_thickness_reduction"])
            receipt = audit["branch_repair"]
            self.assertEqual(receipt["checked_wedges"], report["fluid_wedges"])
            self.assertGreater(receipt["operations"][0]["invalid_wedges"], 0)
            self.assertGreater(receipt["operations"][0]["invalid_splits"], 0)
            self.assertLess(receipt["reduced_nodes"], audit["wall_nodes"])
            self.assertGreaterEqual(receipt["min_retained_fraction"], .25)
            self.assertLessEqual(receipt["max_effective_neighbor_ratio"], 1.5+1e-12)
            archive = out / "fluid_prisms.npz"
            with np.load(archive, allow_pickle=False) as stored:
                data = {k: stored[k] for k in stored.files}
            receipt["operations"][0]["invalid_wedges"] = 0
            data["feedback_receipt"] = np.frombuffer(json.dumps(receipt).encode(), dtype=np.uint8)
            np.savez_compressed(archive, **data)
            manifest_path = out / "manifest.json"
            manifest = load_json(manifest_path)
            manifest["sha256"][archive.name] = _hash(archive)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "receipt differs"):
                check(out)
