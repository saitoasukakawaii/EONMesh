import unittest
import tempfile
from pathlib import Path
from importlib.util import find_spec
from unittest.mock import Mock
import meshio
import numpy as np
from eonmesh.bundle import build,_write_json
from eonmesh.config import load_json
from eonmesh.cycle import run
from tests.benchmark_large_mesh import grid
from eonmesh.quality import analyze


@unittest.skipUnless(find_spec("scipy"),"requires SciPy reference field matching")
class CycleTests(unittest.TestCase):
    def test_resume_without_solver_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p,t=grid(3);r=np.full(len(t),10);a=analyze(p,t,r)
            np.savez(root/"cube.npz",format=np.array(1),points=p,cells=t,regions=r,
                     exterior_faces=a.faces,exterior_tags=np.full(len(a.faces),3))
            _write_json(root/"recipe.json",{"version":1,"units":"m","geometry":{"type":"tet_mesh","path":"cube.npz"}})
            source=root/"mesh";build(root/"recipe.json",source)
            exe=root/"fake";exe.write_text("unit-test-only")
            cfg={"max_levels":2,"max_cells":10000,"eta_target":0.,"refine":{"max_edges":10}}
            def fake(executable,stage,timeout):
                case=load_json(stage/"case.json");m=meshio.read(case["mesh"])
                x=m.points;u=1+x@np.array([1.,2.,3.])+(x*x)@np.array([1.,2.,3.])
                meshio.write_points_cells(stage/"solution.vtu",x,[("tetra",m.get_cells_type("tetra"))],point_data={"u":u})
                (stage/"solve.log").write_text("status=success\n")
                return .1
            first=run(source,root/"cycle",exe,cfg,_solver=fake)
            self.assertEqual(len(first["levels"]),2)
            blocked=Mock(side_effect=AssertionError("completed level must not rerun"))
            second=run(source,root/"cycle",exe,cfg,_solver=blocked)
            self.assertEqual(second["reused_levels"],2)
            blocked.assert_not_called()
            (root/"cycle"/"level-0000"/"solve.log").write_text("modified\n")
            with self.assertRaisesRegex(ValueError,"identity or files changed"):
                run(source,root/"cycle",exe,cfg,_solver=blocked)
