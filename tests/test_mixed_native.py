"""Native mixed workflow: source identity, independent receipt and real backend."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import bundle, hybrid, mixed_native, mixed_workflow
from eonmesh.cli import main
from eonmesh.config import load_json

EXAMPLE=Path(__file__).resolve().parents[1]/"examples"/"hybrid.json"


class NativeMixedWorkflow(unittest.TestCase):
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

    def snapshot(self):
        import shutil
        stage=self.root/"snapshot"
        stage.mkdir()
        for name,path in mixed_workflow._COPIES.items():
            shutil.copyfile(self.source/path,stage/name)
        return mixed_workflow._source(stage)

    def stationary_receipt(self,data,p):
        _,x,_,_,_,_,core,w,wr=data
        groups,*_=mixed_native._family(x,core,w,wr)
        return {"protocol":1,"method":"mixed-elliptic","ranks":p["ranks"],
                "nodes":len(x),"cells":len(core)+len(w),"metric_cells":len(core)+len(w),
                "status":"stationary","energy_before":1.,"energy_after":1.,"step_fraction":0.,
                "max_relative_layer_change":0.,"linear_iterations":0,"rejected_steps":0,
                "before":groups,"after":groups}

    def test_native_transport_and_guard(self):
        data=self.snapshot()
        p=mixed_native.settings({"ranks":2,"weight_power":0})
        records=mixed_native._records(data)
        self.assertEqual(sum(k in (4,6) for k,_,_ in records.values()),
                         len(data[6])+len(data[7]))
        source_report=load_json(self.source/"quality.json")
        self.assertEqual(sum(k in (2,3) for k,_,_ in records.values()),
                         source_report["exterior_triangles"]+source_report["exterior_quads"])
        x=data[1]
        path=self.root/"native.msh"
        path.write_text(mixed_native._mesh_text(x,records))
        np.testing.assert_array_equal(mixed_native._read_mesh(path,x,records),x)
        self.assertTrue(mixed_native._metric_text(x,records,p).startswith("EONMETRIC 2\n"))
        report=self.stationary_receipt(data,p)
        info=mixed_native.audit(data,x.copy(),p,report)
        self.assertEqual(info["moved_nodes"],0)
        report["ranks"]=1
        with self.assertRaisesRegex(ValueError,"receipt identity"):
            mixed_native.audit(data,x.copy(),p,report)
        report["ranks"]=2
        y=x.copy()
        locked=next(iter(mixed_native.mixed_relocate._locked(data[6],data[7],
                         np.full(len(data[6]),10),data[8])))
        y[locked,0]+=1e-7
        with self.assertRaisesRegex(ValueError,"locked vertex"):
            mixed_native.audit(data,y,p,report)
        with self.assertRaisesRegex(ValueError,"SPD"):
            mixed_native.settings({"metric":[1,0,0,0,-1,0,0,0,1]})

    def test_native_format3_mock_transport_and_rehashed_tamper(self):
        # Mock only the external process, not source serialization, backend
        # audit, companion reconstruction, manifest or independent verify.
        exe=self.root/"backend"
        exe.write_bytes(b"synthetic test backend")
        def run(cmd,timeout):
            if "--version" in cmd:
                return mixed_native.VERSION
            src=Path(cmd[cmd.index("--input")+1])
            out=Path(cmd[cmd.index("--output")+1])
            data=mixed_workflow._source(src.parent)
            p=mixed_native.settings({"weight_power":0})
            out.mkdir()
            (out/"optimized.msh").write_bytes(src.read_bytes())
            bundle._write_json(out/"report.json",self.stationary_receipt(data,p))
            return ""
        target=self.root/"optimized"
        with patch.object(mixed_native.shutil,"which",return_value=str(exe)), \
             patch.object(mixed_native,"_invoke",side_effect=run):
            report=mixed_workflow.optimize(self.source,target,{"weight_power":0},native=True)
        self.assertEqual(load_json(target/"hybrid.json")["format"],3)
        self.assertEqual(report["mixed_relocation"]["status"],"stationary")
        with patch.object(mixed_native,"_invoke",side_effect=AssertionError("no backend during check")):
            self.assertEqual(bundle.check(target),report)
        raw=target/"native_metric.eonmetric"
        raw.write_text(raw.read_text().replace("EONMETRIC 2","EONMETRIC 1"))
        manifest=load_json(target/"hybrid.json")
        manifest["sha256"][raw.name]=bundle._hash(raw)
        bundle._write_json(target/"hybrid.json",manifest)
        with self.assertRaisesRegex(ValueError,"metric deck differs"):
            bundle.check(target)

    @unittest.skipUnless(os.environ.get("EONSIM_MESHOPT_MIXED") and os.environ.get("EONSIM_MPIEXEC"),
                         "requires actual mixed native MPI backend")
    def test_real_native_serial_mpi_companion(self):
        original=bundle._hash(self.source/"hybrid.json")
        old=bundle._read(self.source/"tet4"/"volume.vtu")
        results=[]
        for ranks in (1,2):
            out=self.root/f"native-{ranks}"
            cfg=self.root/f"settings-{ranks}.json"
            bundle._write_json(cfg,{"ranks":ranks,"weight_power":0})
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["optimize-mixed",str(self.source),"--native",
                                      "--settings",str(cfg),"-o",str(out)]),0)
                self.assertEqual(main(["check",str(out)]),0)
            result=bundle.check(out)
            self.assertEqual(load_json(out/"hybrid.json")["format"],3)
            raw=load_json(out/"native_report.json")
            self.assertEqual(raw["ranks"],ranks)
            self.assertEqual(raw["status"],"stationary")
            self.assertEqual(result["mixed_relocation"]["status"],"stationary")
            new=bundle._read(out/"tet4"/"volume.vtu")
            np.testing.assert_array_equal(old.points,new.points)
            np.testing.assert_array_equal(old.cells[0].data,new.cells[0].data)
            self.assertEqual(bundle.check(out/"tet4")["interface_nodes"],result["interface_nodes"])
            results.append(new.points)
        np.testing.assert_array_equal(*results)
        self.assertEqual(bundle._hash(self.source/"hybrid.json"),original)
        rejected=self.root/"motion-required"
        with self.assertRaisesRegex(ValueError,"no admissible nonzero"):
            mixed_workflow.optimize(self.source,rejected,{"weight_power":0,"require_motion":True},native=True)
        self.assertFalse(rejected.exists())


if __name__=="__main__":
    unittest.main()
