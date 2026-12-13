import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh.adapt_domain import verify_solid
from eonmesh.bundle import build,check
from eonmesh.config import load_json
from eonmesh.domains import label_faces
from eonmesh.quality import analyze
from eonmesh.tube import generate

EXAMPLES=Path(__file__).resolve().parents[1]/"examples"
MMG=find_spec("scipy") and find_spec("igl") and (
    find_spec("mmg3d") or shutil.which("mmg3d") or shutil.which("mmg3d_O3"))


class FluidOnlyTests(unittest.TestCase):
    def test_solid_geometry_canonical_and_detect_mutation(self):
        cfg=load_json(EXAMPLES/"mmg-fsi.json")
        p,t,r,b=generate(cfg["geometry"],.001)
        a=analyze(p,t,r); tags=label_faces(a,b)
        old=(p,t,r,a,tags)
        perm=np.arange(len(p))[::-1]
        newp=p[perm]; newt=perm[t]
        newa=analyze(newp,newt,r)
        newb={tuple(sorted(perm[list(k)])):v for k,v in b.items()}
        newtags=label_faces(newa,newb)
        verify_solid(old,(newp,newt,r,newa,newtags))
        q=p.copy()
        q[:,0]*=1.01
        z=analyze(q,t,r)
        with self.assertRaisesRegex(ValueError,"changed the solid"):
            verify_solid(old,(q,t,r,z,tags))

    @unittest.skipUnless(MMG,"requires real MMG3D")
    def test_actual_fluid_only_uniform_and_anisotropic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg=load_json(EXAMPLES/"mmg-fsi.json")
            cfg["quality"]["min_mean_ratio"]=0
            for name,mode in (("uniform",{"mode":"uniform","size":.9}),
                              ("tensor",{"mode":"anisotropic","metric":[[.5,0,0],[0,1.5,0],[0,0,1.5]]})):
                config={**cfg,"adapt":{**mode,"domain":"fluid","preserve_surface":True,
                          "quality_guard":{"on_degradation":"rollback","max_min_drop":1,
                                           "max_p05_drop":1,"max_mean_drop":1}}}
                path=root/(name+".json"); path.write_text(json.dumps(config))
                out=root/name
                result=build(path,out)
                self.assertEqual(result,check(out))
                receipt=load_json(out/"adaptation.json")
                self.assertEqual(receipt["domain"],"fluid")
                self.assertEqual(receipt["quality_guard"]["decision"],"accepted")
                self.assertEqual(receipt["before"]["regions"]["20"]["tetrahedra"],
                                 receipt["after"]["regions"]["20"]["tetrahedra"])
                self.assertAlmostEqual(receipt["before"]["regions"]["20"]["mean_ratio"]["min"],
                                       receipt["after"]["regions"]["20"]["mean_ratio"]["min"])
                from eonmesh.adapt_guard import read_snapshot,FILES
                verify_solid(*(read_snapshot(out/f) for f in FILES))
                if name=="tensor":
                    from eonmesh.diagnostics import metric_bundle
                    self.assertEqual(set(metric_bundle(out)["stages"]),{"before","candidate","selected"})

    def test_fluid_only_requires_guard_and_frozen_surface(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=load_json(EXAMPLES/"mmg-fsi.json")
            cfg["adapt"]["domain"]="fluid"
            path=root/"recipe.json";path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,"requires preserve_surface"):
                build(path,root/"out")
