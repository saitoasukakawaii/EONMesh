import unittest
import tempfile
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from eonmesh.fsi_search import _marks,_name,_relative


class FsiSearchTests(unittest.TestCase):
    def test_balanced_material_marks_and_interface_scope(self):
        a=SimpleNamespace(neighbors=np.array([2,-1]),owners=np.array([0,1]))
        data=(None,np.zeros((4,4),int),np.array([10,10,20,20]),a)
        report={"eta_squared":[3.,1.,2.,6.]}
        self.assertEqual(_marks(data,report,"all",.5),[1,4])
        self.assertEqual(_marks(data,report,"interface",.5),[1,3])
        self.assertEqual(_marks(data,report,"interior",.5),[2,4])
        with self.assertRaises(ValueError):_marks(data,report,"unknown",.5)

    def test_reserved_names_and_artifact_escape(self):
        self.assertEqual(_name("interface-20"),"interface-20")
        for value in ("baseline","../case","a b",""):
            with self.assertRaises(ValueError):_name(value)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"file").touch()
            self.assertEqual(_relative(root,"file"),root.resolve()/"file")
            for value in ("/tmp","../x"):
                with self.assertRaises(ValueError):_relative(root,value)

    def test_artifact_cannot_escape_through_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"archive"
            root.mkdir()
            (root/"child").symlink_to(root.parent, target_is_directory=True)
            (root.parent/"file").touch()
            with self.assertRaisesRegex(ValueError,"escapes root"):
                _relative(root,"child/file")
