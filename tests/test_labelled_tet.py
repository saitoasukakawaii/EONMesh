"""Targeted importer regression; no existing large case rerun."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from eonmesh.bundle import build, check
from eonmesh.dissection import generate
from eonmesh.topology import audit_bundle


class LabelledTetTest(unittest.TestCase):
    def test_import_and_reject_duplicate_faces(self):
        cfg = {"type":"dissection","length":12,"radius":3,"wall_thickness":1,
               "flap_thickness":.5,"proximal_cap":2,"axial_size":2,
               "cross_section_size":1,"tears":[{"x_start":4,"x_end":6,"width":1}]}
        points,cells,regions,boundary,anatomy=generate(cfg,1.)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            faces=np.array(list(boundary)); tags=np.array(list(boundary.values()))
            fields=dict(format=np.array(1),points=points,cells=cells,anatomy=anatomy,
                        exterior_faces=faces,exterior_tags=tags)
            np.savez(root/"mesh.npz",**fields)
            recipe={"version":1,"units":"mm","geometry":{"type":"labelled_tet","path":"mesh.npz"},
                    "quality":{"min_mean_ratio":.001}}
            (root/"recipe.json").write_text(json.dumps(recipe),encoding="utf-8")
            result=build(root/"recipe.json",root/"out")
            self.assertEqual(result["tetrahedra"],len(cells))
            self.assertEqual(check(root/"out"),result)
            self.assertTrue(audit_bundle(root/"out")["strict_pass"])
            np.savez(root/"mesh.npz",**{**fields,"exterior_faces":np.vstack((faces,faces[0])),
                     "exterior_tags":np.r_[tags,tags[0]]})
            with self.assertRaisesRegex(ValueError,"duplicate"):
                build(root/"recipe.json",root/"invalid")
            self.assertFalse((root/"invalid").exists())
