"""Spatial mixed conductivity: material-separated source identity and native deck."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import bundle, hybrid, mixed_metric, mixed_native, mixed_workflow
from eonmesh.config import load_json
from eonmesh.domains import split

EXAMPLE=Path(__file__).resolve().parents[1]/"examples"/"hybrid.json"


class SpatialMixedMetric(unittest.TestCase):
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
        self.data=mixed_metric._source(self.source)
        self.h=self.source/"hybrid.json"
        self.c=self.source/"tet4"/"manifest.json"
        self.recoveries={}
        self.expected={}
        for d in split(*self.data[1:6]):
            path=self.root/d.name;path.mkdir()
            # Independent deterministic material-dependent SPD nodal field.
            # Different tensors at every shared fluid/solid node.
            m=np.broadcast_to(np.eye(3),(len(d.points),3,3)).copy()
            m[:,0,0]=1.+20*d.points[:,0]
            m[:,0,1]=m[:,1,0]=.04
            m*=1. if d.name=="fluid" else 2.
            self.expected[d.region]={int(i):v for i,v in zip(d.global_ids,m)}
            meshio.write_points_cells(path/"metric.vtu",d.points,[("tetra",d.cells)],
                                     point_data={"Metric_per_m2":m.reshape(-1,9)})
            bundle._write_json(path/"metric.json",{"format":1,
                "method":"topology-local-quadratic-recovery","domain":d.name,
                "source_manifest_sha256":bundle._hash(self.c),
                "metric_sha256":bundle._hash(path/"metric.vtu"),
                "field_sha256":"a"*64})
            self.recoveries[d.name]=path

    def export(self):
        path=self.root/"metric"
        mixed_metric.export(self.source,path,**self.recoveries)
        return path

    def test_material_vertex_averages_and_source_identity(self):
        path=self.export()
        arrays,report=mixed_metric.load(path,self.data,self.h,self.c)
        records=mixed_native._records(self.data)
        values=mixed_metric.cell_tensors(self.data,records,arrays)
        for eid,(kind,tag,ids) in records.items():
            if kind in (4,6):
                expected=sum(self.expected[tag][i-1] for i in ids)/len(ids)
                np.testing.assert_allclose(values[eid],expected,rtol=1e-14,atol=0)
        self.assertGreater(len({tuple(v.ravel()) for v in values.values()}),2)
        shared=np.intersect1d(arrays["fluid_ids"],arrays["solid_ids"])
        self.assertGreater(len(shared),0)
        for i in shared:
            np.testing.assert_allclose(self.expected[20][i],2*self.expected[10][i])
        p=mixed_native.settings({})
        text=mixed_native._metric_text(self.data[1],records,p,tensors=values)
        rows=text.splitlines()
        start=rows.index(f"cells {len(values)}")
        for line in rows[start+1:-1]:
            a=line.split();eid,width=int(a[0]),int(a[2])
            self.assertEqual(width,len(records[eid][2]))
            np.testing.assert_array_equal(np.array(list(map(float,a[3+width:]))).reshape(3,3),
                                          values[eid])
        manifest=path/"mixed_metric.json"
        report["source_hybrid_sha256"]="0"*64
        bundle._write_json(manifest,report)
        with self.assertRaisesRegex(ValueError,"source identity"):
            mixed_metric.load(path,self.data,self.h,self.c)

    def test_reject_missing_material_and_non_spd(self):
        with self.assertRaisesRegex(ValueError,"exactly one recovery per material"):
            mixed_metric.export(self.source,self.root/"missing",fluid=self.recoveries["fluid"])
        path=self.recoveries["fluid"]
        mesh=bundle._read(path/"metric.vtu")
        mesh.point_data["Metric_per_m2"][0,0]=-1
        meshio.write(path/"metric.vtu",mesh)
        receipt=load_json(path/"metric.json")
        receipt["metric_sha256"]=bundle._hash(path/"metric.vtu")
        bundle._write_json(path/"metric.json",receipt)
        with self.assertRaisesRegex(ValueError,"SPD"):
            self.export()

    def test_format4_mock_backend_and_rehashed_deck_tamper(self):
        metric=self.export()
        exe=self.root/"backend";exe.write_bytes(b"mock")
        def run(cmd,timeout):
            if "--version" in cmd:
                return mixed_native.VERSION
            src=Path(cmd[cmd.index("--input")+1])
            out=Path(cmd[cmd.index("--output")+1])
            data=mixed_workflow._source(src.parent)
            x=data[1]
            groups,*_=mixed_native._family(x,*data[6:9])
            out.mkdir()
            (out/"optimized.msh").write_bytes(src.read_bytes())
            bundle._write_json(out/"report.json",{
                "protocol":1,"method":"mixed-elliptic","ranks":1,"nodes":len(x),
                "cells":len(data[6])+len(data[7]),"metric_cells":len(data[6])+len(data[7]),
                "status":"stationary","energy_before":1.,"energy_after":1.,
                "step_fraction":0.,"max_relative_layer_change":0.,
                "linear_iterations":0,"rejected_steps":0,"before":groups,"after":groups})
            return ""
        out=self.root/"native"
        with patch.object(mixed_native.shutil,"which",return_value=str(exe)), \
             patch.object(mixed_native,"_invoke",side_effect=run):
            receipt=mixed_workflow.optimize(self.source,out,{},native=True,metric_bundle=metric)
        self.assertEqual(load_json(out/"hybrid.json")["format"],4)
        self.assertEqual(receipt["mixed_relocation"]["proposal_geometry"]["metric_mode"],
                         "material-nodal-spd-mean")
        with patch.object(mixed_native,"_invoke",side_effect=AssertionError("offline check must not solve")):
            self.assertEqual(bundle.check(out),receipt)
        with self.assertRaisesRegex(ValueError,"constant metric override"):
            mixed_workflow.optimize(self.source,self.root/"conflict",{"metric":[1,0,0,0,1,0,0,0,1]},
                                    native=True,metric_bundle=metric)
        raw=out/"native_metric.eonmetric"
        lines=raw.read_text().splitlines()
        lines[-2]=lines[-2].rsplit(" ",1)[0]+" 99"
        raw.write_text("\n".join(lines)+"\n")
        manifest=load_json(out/"hybrid.json")
        manifest["sha256"][raw.name]=bundle._hash(raw)
        bundle._write_json(out/"hybrid.json",manifest)
        with self.assertRaisesRegex(ValueError,"metric deck differs"):
            bundle.check(out)

    @unittest.skipUnless(os.environ.get("EONSIM_MESHOPT_MIXED") and os.environ.get("EONSIM_MPIEXEC"),
                         "requires actual mixed native MPI backend")
    def test_actual_spatial_metric_native_serial_and_mpi(self):
        metric=self.export()
        reports=[];proposals=[];coords=[]
        for ranks in (1,2):
            out=self.root/f"run{ranks}"
            receipt=mixed_workflow.optimize(self.source,out,{"ranks":ranks,"weight_power":0.},
                                            native=True,metric_bundle=metric)
            self.assertEqual(bundle.check(out),receipt)
            reports.append(load_json(out/"native_report.json"))
            proposals.append(np.load(out/"proposal.npy",allow_pickle=False))
            coords.append(bundle._read(out/"tet4"/"volume.vtu").points)
            self.assertEqual(reports[-1]["ranks"],ranks)
        scale=float(np.ptp(self.data[1],axis=0).max())
        np.testing.assert_allclose(proposals[0],proposals[1],rtol=0,atol=scale*2e-7)
        np.testing.assert_allclose(coords[0],coords[1],rtol=0,atol=scale*2e-7)
        self.assertEqual(reports[0]["status"],reports[1]["status"])


if __name__=="__main__":
    unittest.main()
