import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from eonmesh import cut_volume
from eonmesh.bundle import build
from eonmesh.partition import _load
from eonmesh.schema import load_json

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TreeTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("igl"), "requires libigl")
    def test_balance_propagates_and_respects_patch(self):
        cfg = load_json(EXAMPLES / "octree.json")
        tree = cfg["octree"]
        tree.update(
            boundary_depth=1,
            max_depth=6,
            zones=[dict(center_m=[0.0009, 0.00031, -0.00007], radius_m=0.00002, depth=6)],
        )
        with TemporaryDirectory() as root:
            src = Path(root) / "src"
            build(EXAMPLES / "regrid-tube.json", src)
            p, t, r, _, tags, _ = _load(src)
        _, archive, info = cut_volume.generate(p, t, r, tags, cfg)
        self.assertGreater(info["octree"]["balance_passes"], 1)
        self.assertLess(info["fragments"], 5000)
        depth = archive["fragments.npz"]["Depth"]
        self.assertEqual(depth.max(), 6)
        self.assertLess(depth.min(), depth.max() - 1)
        for message, options in (
            ("unknown", dict(cfg, octree=dict(tree, tags=[9]))),
            ("outside", dict(cfg, octree=dict(tree, origin_m=[0] * 3))),
            ("budget", dict(cfg, max_fragments=len(t))),
            ("budget", dict(cfg, max_plane_tests=1)),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                cut_volume.generate(p, t, r, tags, options)

    def test_options_are_exclusive(self):
        cfg = load_json(EXAMPLES / "octree.json")
        for override in (
            {"max_depth": True},
            {"tags": [3, 3]},
            {"zones": [dict(center_m=[0] * 3, radius_m=1, depth=7)]},
            {"size_m": 0},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                cut_volume.settings(dict(cfg, octree={**cfg["octree"], **override}))
        for extra in ({"spacing_m": 1}, {"combine": False}, {"merge_below_fraction": 0.01}):
            with self.assertRaises(ValueError):
                cut_volume.settings(dict(cfg, **extra))

    @unittest.skipUnless(find_spec("igl"), "requires libigl")
    def test_material_leaves_and_face_conformity(self):
        cfg = load_json(EXAMPLES / "octree.json")
        with TemporaryDirectory() as root:
            src, dest = Path(root) / "src", Path(root) / "tree"
            build(EXAMPLES / "regrid-tube.json", src)
            result = cut_volume.export(src, cfg, dest)
            self.assertEqual(result, cut_volume.verify(src, dest))
            self.assertGreater(result["fragments"], result["octree"]["occupied_leaves"])
            self.assertLess(result["target_coverage_error"], 1e-12)
            with np.load(dest / "polyhedra.npz") as a, np.load(dest / "fragments.npz") as f:
                d = f["Depth"]
                self.assertEqual(d.max(), 4)
                owner, neighbor = a["owner"], a["neighbor"]
                inside = neighbor >= 0
                jump = abs(d[owner[inside]] - d[neighbor[inside]])
                self.assertEqual(jump.max(), 1)
                self.assertGreaterEqual(d[owner[a["tags"] == 3]].min(), 3)
                self.assertGreaterEqual(d[neighbor[a["tags"] == 3]].min(), 3)
                ids = f["cell"]
                step = cfg["octree"]["size_m"] / np.exp2(d[ids, None])
                coord = (f["fragment_centroids"] - cfg["octree"]["origin_m"]) / step - f["GridIJK"][
                    ids
                ]
                self.assertTrue(((coord >= 0) & (coord <= 1)).all())
