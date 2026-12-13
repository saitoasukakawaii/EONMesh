import json
import tempfile
import unittest
from pathlib import Path
from importlib.util import find_spec
import numpy as np
import meshio

from eonmesh.bundle import build,_write_json,_hash
from eonmesh.partition import _load
from eonmesh.transform import transform,verify
from eonmesh.prolong import lineage,project,transfer,_domain
from eonmesh.domains import split,interface_pairs


class InterfaceTransferTests(unittest.TestCase):
    def setup_mesh(self,root):
        cfg={"version":1,"units":"m","geometry":{"type":"tube","sectors":8,
              "stations":[{"x":0,"radius":1,"thickness":.2},{"x":2,"radius":1,"thickness":.2}],
              "radial_layers":2,"axial_size":.5,"wall_layers":2}}
        _write_json(root/"recipe.json",cfg)
        mesh=root/"source";build(root/"recipe.json",mesh)
        old=_load(mesh);p,t,r,a,tags,_=old
        marks={"source_manifest_sha256":_hash(mesh/"manifest.json"),
               "marked_cell_ids":list(range(1,len(t)+1))}
        target=root/"derived"
        receipt=transform(mesh,target,"refine",{"edge_policy":"interface","parts":4,
                          "workers":2,"max_edges":20},marks)
        self.assertTrue(receipt["operations"])
        self.assertEqual(receipt,verify(mesh,target))
        return mesh,target

    def test_interface_splits_and_conservative_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);mesh,target=self.setup_mesh(root)
            old,new,edges,parent=lineage(mesh,target)
            a,b=old[3],new[3]
            self.assertGreater(b.report["interface_faces"],a.report["interface_faces"])
            for data in (old,new):
                p,t,r,a,tags,_=data
                interface_pairs(*split(p,t,r,a,tags))
            for name in ("fluid","solid"):
                p,t,ids,ci=_domain(old,name)
                values=p@np.array([1.,2.,3.])+2
                constant=np.arange(len(t),dtype=float)+.5
                out,report=project(old,new,edges,parent,name,{"u":values},{"q":constant})
                np.testing.assert_allclose(out.point_data["u"],out.points@np.array([1.,2.,3.])+2,rtol=1e-14)
                for v in report.values():np.testing.assert_allclose(v["before"],v["after"],rtol=1e-12)

    @unittest.skipUnless(find_spec("scipy"),"requires SciPy for snapshot matching")
    def test_history_and_tampered_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);mesh,target=self.setup_mesh(root)
            old=_load(mesh)
            levels=[]
            for time in (.01,.02):
                level={"time":time,"domains":{}}
                for name in ("fluid","solid"):
                    p,t,_,_=_domain(old,name)
                    d=time*.01*p
                    path=f"{name}-{time}.vtu"
                    meshio.write_points_cells(root/path,p+d,[("tetra",t)],
                           point_data={"d":d,"v":p*time},cell_data={"c":[np.ones(len(t))*time]})
                    level["domains"][name]={"path":path,"point_fields":["d","v"],
                                  "cell_fields":["c"],"coordinate_displacement":"d"}
                levels.append(level)
            spec=root/"history-spec.json";_write_json(spec,{"version":1,"levels":levels})
            report=transfer(mesh,target,spec,root/"history")
            self.assertEqual(len(report["levels"]),2)
            self.assertEqual(report, json.loads((root/"history"/"history.json").read_text()))
            bad=meshio.read(root/levels[0]["domains"]["fluid"]["path"])
            bad.points[0,0]+=.001
            meshio.write(root/levels[0]["domains"]["fluid"]["path"],bad)
            with self.assertRaisesRegex(ValueError,"reference coordinates"):
                transfer(mesh,target,spec,root/"bad")
