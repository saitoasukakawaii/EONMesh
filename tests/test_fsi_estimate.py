import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from importlib.util import find_spec
import numpy as np
import meshio
from eonmesh.fsi_estimate import indicators,solid_piola,estimate_fsi
from eonmesh.cavity import oriented
from eonmesh.bundle import build,_write_json,_read
from eonmesh.domains import split
from eonmesh.quality import analyze
from eonmesh.partition import _load

CFG={"viscosity":1.,"young":100.,"poisson":.3,"traction_scale_pa":1.,
     "velocity_scale_m_s":1.,"length_scale_m":1.,"theta":.5}


class FsiIndicatorTests(unittest.TestCase):
    def fixture(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[.2,.2,1.],[.2,.2,-1.]])
        t=oriented(p,[[0,1,2,3],[0,1,2,4]])
        r=np.array([10,20])
        z=np.zeros_like(p)
        return p,t,r,{"mesh_displacement":z.copy(),"velocity":z.copy(),"pressure":np.zeros(len(p))},               {"displacement":z.copy(),"velocity":z.copy()}

    def test_zero_and_known_interface_traction(self):
        p,t,r,f,s=self.fixture()
        q=indicators(p,t,r,f,s,CFG)
        self.assertEqual(q["marked_cell_ids"],[])
        self.assertAlmostEqual(sum(q["eta_squared"]),0)
        f["pressure"][:]=2.
        q=indicators(p,t,r,f,s,CFG)
        # Reference face area=.5, longest edge=sqrt(2), total V=1/3.
        expected=np.sqrt(2)*.5/(1/3)*4
        self.assertAlmostEqual(q["components"]["interface_traction"],expected)
        np.testing.assert_allclose(q["eta_squared"],[expected/2]*2)
        self.assertEqual(q["marked_cell_ids"],[1,2])

    def test_endpoint_momentum_exact_integrals(self):
        p,t,r,f,s=self.fixture()
        f["mesh_velocity"]=np.zeros_like(p)
        f["fluid_algorithmic_acceleration"]=np.tile([2.,0.,0.],(len(p),1))
        s["algorithmic_acceleration"]=np.tile([0.,3.,0.],(len(p),1))
        cfg={**CFG,"endpoint_momentum":{"fluid_density":2.,"solid_density":3.}}
        q=indicators(p,t,r,f,s,cfg)
        # Equal volume tetrahedra. Constant strong residual magnitudes 4 and 9.
        # Longest reference edge has length sqrt(2).
        self.assertAlmostEqual(q["components"]["fluid_endpoint_momentum"],16.)
        self.assertAlmostEqual(q["components"]["solid_endpoint_momentum"],81.)
        self.assertAlmostEqual(sum(q["eta_squared"]),97.)
        # ALE convection uses velocity minus mesh velocity, not fluid velocity alone.
        f["velocity"]=p.copy();f["mesh_velocity"]=p.copy()
        f["fluid_algorithmic_acceleration"][:]=0
        q=indicators(p,t,r,f,s,cfg)
        self.assertAlmostEqual(q["components"]["fluid_endpoint_momentum"],0.)
        f["mesh_velocity"][:]=0
        q=indicators(p,t,r,f,s,cfg)
        self.assertGreater(q["components"]["fluid_endpoint_momentum"],0.)

    def test_piola_finite_strain_formula(self):
        F=np.diag([1.1,.9,1.2])
        J=np.linalg.det(F);mu=100/2.6;lam=100*.3/(1.3*.4)
        expected=mu*F+(lam*np.log(J)-mu)*np.linalg.inv(F).T
        np.testing.assert_allclose(solid_piola(F,100,.3),expected)
        np.testing.assert_allclose(solid_piola(np.eye(3),100,.3),0,atol=1e-14)
        with self.assertRaisesRegex(ValueError,"positive Jacobian"):
            solid_piola(np.diag([-1.,1.,1.]),100,.3)

    @unittest.skipUnless(find_spec("scipy"),"requires SciPy snapshot mapping")
    def test_source_linked_snapshot_mapping(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg={"version":1,"units":"m","geometry":{"type":"tube","sectors":8,
                 "stations":[{"x":0,"radius":1,"thickness":.2},{"x":2,"radius":1,"thickness":.2}],
                 "radial_layers":2,"axial_size":.5,"wall_layers":1}}
            _write_json(root/"recipe.json",cfg);build(root/"recipe.json",root/"mesh")
            p,t,r,a,tags,_=_load(root/"mesh")
            f,s=split(p,t,r,a,tags)
            for d,disp,name in ((f,"mesh_displacement","fluid"),(s,"displacement","solid")):
                z=np.zeros_like(d.points)
                fields={disp:z,"velocity":z}
                if name=="fluid":fields["pressure"]=np.ones(len(z))
                # Reorder coordinates and connectivity, not just field arrays.
                permutation=np.arange(len(z))[::-1]
                meshio.write_points_cells(root/(name+".vtu"),d.points[permutation],
                   [("tetra",permutation[d.cells])],point_data={k:v[permutation] for k,v in fields.items()})
            q=estimate_fsi(root/"mesh",root/"fluid.vtu",root/"solid.vtu",CFG)
            self.assertGreater(q["components"]["interface_traction"],0)
            self.assertEqual(q["max_interface_displacement_jump_m"],0)
            self.assertTrue(q["marked_cell_ids"])
            mesh=_read(root/"solid.vtu");mesh.points[0,0]+=.01
            meshio.write(root/"solid.vtu",mesh)
            with self.assertRaisesRegex(ValueError,"reference coordinates"):
                estimate_fsi(root/"mesh",root/"fluid.vtu",root/"solid.vtu",CFG)
