import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import meshio
from eonmesh.bundle import build,_hash
from eonmesh.partition import export_partition,check_partition
from eonmesh.estimate import indicator,mark,estimate,stokes_indicator
from eonmesh.refine import refine
from eonmesh.transform import transform,verify
from tests.benchmark_large_mesh import grid


class RefineTests(unittest.TestCase):
    def test_exact_affine_residual_and_dorfler(self):
        p,t=grid(2)
        e=indicator(p,t,p@np.array([1.,2.,3.]),0)
        self.assertLess(e.sum(),1e-24)
        np.testing.assert_array_equal(mark([4.,3.,2.,1.],.7),[0,1])
        self.assertEqual(len(mark([0.,0.],.5)),0)

    def test_stokes_exact_affine_and_nonzero_residual(self):
        p,t=grid(2)
        velocity=np.column_stack((2*p[:,1],np.zeros(len(p)),np.zeros(len(p))))
        pressure=p[:,0]+2*p[:,2]
        eta=stokes_indicator(p,t,velocity,pressure,1.,[1.,0.,2.])
        self.assertLess(eta.sum(),1e-24)
        self.assertGreater(stokes_indicator(p,t,velocity,pressure).sum(),0)
        velocity[:,0]=p[:,0]
        self.assertGreater(stokes_indicator(p,t,velocity,np.zeros(len(p))).sum(),0)

    def test_parallel_edge_star_determinism(self):
        p,t=grid(3);r=np.full(len(t),10)
        marks=np.arange(len(t))
        a=refine(p,t,r,marks,{"parts":4,"workers":1,"max_edges":12})
        b=refine(p,t,r,marks,{"parts":4,"workers":3,"max_edges":12})
        self.assertGreater(len(a[3]),0)
        for x,y in zip(a[:3],b[:3]):np.testing.assert_array_equal(x,y)
        self.assertEqual(a[3],b[3])
        self.assertGreater(len(a[1]),len(t))

    def test_bundle_roundtrip_and_parallel_export(self):
        from eonmesh.quality import analyze
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p,t=grid(3);r=np.full(len(t),10)
            a=analyze(p,t,r)
            np.savez(root/"mesh.npz",format=np.array(1),points=p,cells=t,regions=r,
                     exterior_faces=a.faces,exterior_tags=np.full(len(a.faces),3))
            recipe={"version":1,"units":"m","geometry":{"type":"tet_mesh","path":"mesh.npz"}}
            (root/"recipe.json").write_text(json.dumps(recipe))
            source=root/"source";build(root/"recipe.json",source)
            meshio.write_points_cells(root/"field.vtu",p,[("tetra",t)],point_data={"u":np.sum(p*p,axis=1)})
            marks=estimate(source,root/"field.vtu",rhs=-6.,theta=.6)
            out=root/"refined";rec=transform(source,out,"refine",{"parts":4,"workers":2,"max_edges":20},marks)
            self.assertGreater(len(rec["operations"]),0)
            self.assertEqual(rec,verify(source,out))
            x=export_partition(out/"mesh",root/"p1",4,workers=1)
            y=export_partition(out/"mesh",root/"p2",4,workers=2)
            self.assertEqual(x["ranks"],y["ranks"])
            self.assertEqual(y,check_partition(out/"mesh",root/"p2"))
            bad=json.loads((out/"transform.json").read_text());bad["operations"][0]["cells"]=[]
            (out/"transform.json").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,"edge star"):
                verify(source,out)
