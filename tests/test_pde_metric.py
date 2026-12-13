"""Test source identity and optional real solver path."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import meshio
import numpy as np

from eonmesh.bundle import _hash, build
from eonmesh.config import load_json
from eonmesh.pde_metric import cell_metrics, export
from eonmesh.partition import _load

EXAMPLES=Path(__file__).resolve().parents[1]/"examples"


class MetricDeck(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/"mesh"
        cfg=load_json(EXAMPLES/"tube-cfd.json")
        cfg["geometry"].update(sectors=8,radial_layers=2,axial_size=5)
        recipe=self.root/"recipe.json";recipe.write_text(json.dumps(cfg))
        build(recipe,self.source)
        self.points,self.cells,*_=_load(self.source)
        self.metric=self.root/"metric";self.metric.mkdir()
        self.nodal=np.broadcast_to(np.eye(3),(len(self.points),3,3)).copy()
        self.nodal[:,0,0]=1+10*self.points[:,0]
        self.nodal[:,0,1]=self.nodal[:,1,0]=.03
        self.write_fixture()

    def write_fixture(self):
        path=self.metric/"metric.vtu"
        meshio.write_points_cells(path,self.points,[("tetra",self.cells)],
                                  point_data={"Metric_per_m2":self.nodal.reshape(-1,9)})
        (self.metric/"metric.json").write_text(json.dumps({"format":1,
            "method":"topology-local-quadratic-recovery","domain":"all",
            "source_manifest_sha256":_hash(self.source/"manifest.json"),
            "metric_sha256":_hash(path)}))

    def test_cell_average_and_identity(self):
        dest=self.root/"deck"
        report=export(self.source,self.metric,dest)
        self.assertEqual(report["cells"],len(self.cells))
        self.assertEqual(_hash(dest/"mesh.msh"),_hash(self.source/"fluid.msh"))
        rows=(dest/"metric.eonmetric").read_text().splitlines()
        self.assertEqual(rows[0],"EONMETRIC 1")
        self.assertEqual(rows[-1],"end")
        i=rows.index(f"cells {len(self.cells)}")
        nodes={int(v[0]):tuple(map(float,v[1:])) for v in (r.split() for r in rows[2:i])}
        lookup={tuple(v):j for j,v in enumerate(self.points)}
        for line in rows[i+1:-1]:
            v=line.split()
            corners=[lookup[nodes[int(j)]] for j in v[2:6]]
            M=np.array(list(map(float,v[6:]))).reshape(3,3)
            np.testing.assert_allclose(M,self.nodal[corners].mean(axis=0),rtol=1e-14)

    def test_invalid_or_stale_metric(self):
        self.nodal[0,0,0]=-1
        self.write_fixture()
        out=self.root/"bad"
        with self.assertRaisesRegex(ValueError,"SPD"):
            export(self.source,self.metric,out)
        self.assertFalse(out.exists())
        self.nodal[0,0,0]=1
        self.write_fixture()
        data=load_json(self.metric/"metric.json")
        data["source_manifest_sha256"]="0"*64
        (self.metric/"metric.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"source manifest"):
            export(self.source,self.metric,out)
        self.assertFalse(out.exists())

    @unittest.skipUnless(os.environ.get("EONSIM_MESHOPT_METRIC") and os.environ.get("EONSIM_MPIEXEC"),
                         "requires pinned actual backend")
    def test_real_hessian_metric_backend(self):
        from eonmesh.hessian import export as recover
        field=self.root/"field.vtu"
        x,y,z=self.points.T
        u=10000*(x*x+2*y*y+3*z*z+.2*x*y)
        meshio.write_points_cells(field,self.points,[("tetra",self.cells)],point_data={"u":u})
        recovered=self.root/"recovered"
        recover(self.source,field,recovered,{"min_size_m":.0002,"max_size_m":.01,
            "interpolation_tolerance":.005,"rings":8,"min_neighbors":12,"max_condition":1e8})
        deck=self.root/"real-deck";export(self.source,recovered,deck)
        from eonmesh import pdeopt
        from eonmesh.bundle import _read
        original=_read(deck/"mesh.msh")
        for method in ("mmpde","elliptic-tensor"):
            coordinates=[]
            for ranks in (1,2):
                prefix=f"{method}-{ranks}"
                out=self.root/(prefix+".msh");report=self.root/(prefix+".json")
                cmd=[os.environ["EONSIM_MESHOPT_METRIC"],"--input",str(deck/"mesh.msh"),
                     "--output",str(out),"--report",str(report),"--method",method,
                     "--metric-file",str(deck/"metric.eonmetric"),"--iterations","3"]
                if ranks==2:
                    cmd=[os.environ["EONSIM_MPIEXEC"],"-n","2",*cmd,
                         "--partition-dir",str(self.root/(prefix+"-part"))]
                run=subprocess.run(cmd,capture_output=True,text=True,timeout=90)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)
                receipt=load_json(report)
                self.assertEqual(receipt["metric_cells"],len(self.cells))
                self.assertEqual(receipt["ranks"],ranks)
                actual=_read(out)
                self.assertEqual([b.type for b in actual.cells],[b.type for b in original.cells])
                for a,b in zip(actual.cells,original.cells):
                    np.testing.assert_array_equal(a.data,b.data)
                for name in ("gmsh:physical","gmsh:geometrical"):
                    for a,b in zip(actual.cell_data[name],original.cell_data[name]):
                        np.testing.assert_array_equal(a,b)
                tet=original.cells_dict["tetra"]
                region=np.full(len(tet),10)
                controls=pdeopt.settings({"method":method,"iterations":3,"ranks":ranks})
                before,after=pdeopt.verify_geometry(original.points,actual.points,tet,region,controls,0.)
                pdeopt._compare_report(receipt,before,after,method,ranks)
                coordinates.append(actual.points)
            # Both methods must transport identical geometry at either rank count.
            np.testing.assert_allclose(coordinates[0],coordinates[1],rtol=0,atol=1e-9)
