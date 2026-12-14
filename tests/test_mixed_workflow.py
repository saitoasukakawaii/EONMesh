"""MOPT-29 mixed-bundle acceptance, companion identity and rollback."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import bundle, hybrid, mixed_workflow
from eonmesh.cli import main
from eonmesh.config import load_json

EXAMPLE=Path(__file__).resolve().parents[1]/"examples"/"hybrid.json"


class MixedWorkflow(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        cfg=load_json(EXAMPLE)
        cfg["geometry"].update(sectors=8,axial_size=3,radial_layers=3,prism_layers=2)
        self.recipe=self.root/"recipe.json"
        bundle._write_json(self.recipe,cfg)
        self.source=self.root/"source"
        hybrid.build(self.recipe,self.source)

    def test_cli_bundle_companion_and_rehashed_tamper(self):
        source_hash=bundle._hash(self.source/"hybrid.json")
        target=self.root/"optimized"
        settings=self.root/"settings.json"
        bundle._write_json(settings,{"passes":1,"max_moves":100})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["optimize-mixed",str(self.source),"--settings",str(settings),
                                   "-o",str(target)]),0)
            self.assertEqual(main(["check",str(target)]),0)
        receipt=bundle.check(target)["mixed_relocation"]
        self.assertIn(receipt["status"],("accepted","damped","stationary","companion_stalled"))
        self.assertGreaterEqual(receipt["geometry"]["tet_min_after"],
                                receipt["geometry"]["tet_min_before"]-1e-12)
        self.assertGreaterEqual(receipt["geometry"]["wedge_min_after"],
                                receipt["geometry"]["wedge_min_before"]-1e-12)
        old=bundle._read(self.source/"tet4"/"volume.vtu")
        new=bundle._read(target/"tet4"/"volume.vtu")
        mixed=bundle._read(target/"volume.vtu")
        np.testing.assert_array_equal(old.cells[0].data,new.cells[0].data)
        np.testing.assert_array_equal(old.cell_data["RegionID"][0],new.cell_data["RegionID"][0])
        np.testing.assert_array_equal(new.points,mixed.points)
        wall=bundle._read(self.source/"tet4"/"boundaries.vtu").point_data["VolumeNodeID"]-1
        np.testing.assert_array_equal(old.points[wall],new.points[wall])
        self.assertEqual(bundle._hash(self.source/"hybrid.json"),source_hash)
        self.assertEqual(hybrid.check(self.source),load_json(self.source/"quality.json"))
        with self.assertRaises(FileExistsError):
            mixed_workflow.optimize(self.source,target)
        # A self-consistent changed hash must not bypass the independent check.
        raw=target/"proposal.npy"
        proposal=np.load(raw,allow_pickle=False)
        proposal[wall[0],0]+=1e-7
        np.save(raw,proposal,allow_pickle=False)
        manifest=load_json(target/"hybrid.json")
        manifest["sha256"]["proposal.npy"]=bundle._hash(raw)
        bundle._write_json(target/"hybrid.json",manifest)
        with self.assertRaises(ValueError):
            bundle.check(target)

    def test_required_motion_stalls_without_publication(self):
        target=self.root/"rejected"
        with patch.object(mixed_workflow.mixed_relocate,"relocate",
                          side_effect=lambda x,*args,**kwargs:(x.copy(),{})):
            with self.assertRaisesRegex(ValueError,"no admissible nonzero"):
                mixed_workflow.optimize(self.source,target,{"require_motion":True})
        self.assertFalse(target.exists())
        self.assertTrue((self.source/"hybrid.json").is_file())


if __name__=="__main__":
    unittest.main()
