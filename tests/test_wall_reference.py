import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.wall_reference import interpolate
from eonmesh.surface import generate
from eonmesh.bundle import build,check
from eonmesh.config import load_json

EXAMPLES=Path(__file__).resolve().parents[1]/"examples"

@unittest.skipUnless(find_spec("igl"),"requires libigl")
class ReferenceNormalTests(unittest.TestCase):
    def test_interpolation_shared_edge_and_off_surface_rejection(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,1.]])
        f=np.array([[0,1,2],[0,3,1]])
        v=np.array([[1.,0,1],[1.,1,0],[0,0,1],[0,1,0]])
        q=np.array([[.5,0,0],[.2,.3,0],[.2,0,.3]])
        expected=np.array([.5*(v[0]+v[1]),.5*v[0]+.2*v[1]+.3*v[2],
                           .5*v[0]+.2*v[1]+.3*v[3]])
        np.testing.assert_allclose(interpolate(p,f,v,q,1e-10),expected,atol=1e-14)
        np.testing.assert_allclose(interpolate(p,f[::-1],v,q,1e-10),expected,atol=1e-14)
        with self.assertRaisesRegex(ValueError,"reference PLC"):
            interpolate(p,f,v,np.array([[.5,.3,.3]]),1e-10)

    @unittest.skipUnless(find_spec("tetgen"),"requires real TetGen")
    def test_reference_wall_roundtrip(self):
        cfg=load_json(EXAMPLES/"surface-fsi.json")
        g=cfg["geometry"];g["path"]=str(EXAMPLES/"lumen.obj")
        g["wall"].update(normal_source="reference",normal_weighting="angle",smoothing_iterations=1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/"recipe.json";path.write_text(json.dumps(cfg))
            result=build(path,root/"out")
            self.assertEqual(result,check(root/"out"))
            self.assertEqual(result["mode"],"fsi")
