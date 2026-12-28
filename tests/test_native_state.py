import tempfile
import unittest
from pathlib import Path
import numpy as np

from eonmesh.native_state import generation,settings,_check_exterior_faces
from eonmesh.adaptive_accept import decision


class NativeStateTests(unittest.TestCase):
    def test_pointer_and_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/"generation_123";p.mkdir()
            (root/"current").write_text("EONSim_checkpoint_v3 generation_123\n")
            (p/"manifest").write_text("EONSim_checkpoint_v3 1 3 0.006 0.002\n")
            (p/"state_rank0.h5").touch()
            selected,clock=generation(root)
            self.assertEqual(selected,p.resolve())
            self.assertEqual(clock["step"],3)
            (root/"current").write_text("EONSim_checkpoint_v3 ../generation_123\n")
            with self.assertRaisesRegex(ValueError,"current pointer"):
                generation(root)
        with self.assertRaises(ValueError):settings({"scheme":"unknown"})

    def test_source_exterior_triangle_tag_multiset(self):
        faces=np.array([[0,1,2],[1,2,3],[0,2,4]])
        tags=np.array([1,2,14])
        # Local ordering and orientation are immaterial.
        _check_exterior_faces(faces[::-1,::-1],tags[::-1],faces,tags)
        invalid=[(faces,np.array([2,1,14])),
                 (faces[:-1],tags[:-1]),
                 (np.vstack((faces,faces[0])),np.r_[tags,tags[0]]),
                 (np.array([[0,1,2],[1,2,3],[0,1,4]]),tags)]
        for actual,labels in invalid:
            with self.subTest(faces=actual.tolist(),tags=labels.tolist()):
                with self.assertRaisesRegex(ValueError,"exterior faces/tags"):
                    _check_exterior_faces(actual,labels,faces,tags)

    def test_fsi_candidate_gates(self):
        def row(total,interface,region1,region2):
            return {"settings":{"theta":.5},"estimator":"endpoint","eta_squared":[total],
                    "components":{"interface_traction":interface},"per_region_eta_squared":{"10":region1,"20":region2},
                    "max_interface_displacement_jump_m":0.,"max_interface_velocity_jump_m_s":0.,
                    "min_fluid_J":.9,"min_solid_J":.9}
        before=row(.0427655,.0016658,.0408687,.0018968)
        interior=row(.0415670,.0020696,.0397197,.0018473)
        interface=row(.070009,.001551,.063359,.00665)
        good=row(.038,.0014,.0365,.0015)
        self.assertFalse(decision(before,interior,1620,1981,{})["accepted"])
        self.assertIn("interface_traction",decision(before,interior,1620,1981,{})["reasons"])
        self.assertIn("total_indicator",decision(before,interface,1620,1760,{})["reasons"])
        self.assertTrue(decision(before,good,1620,1800,{})["accepted"])
