import tempfile
import unittest
from pathlib import Path
from eonmesh.fsi_cycle import _history,_selection,settings,_archive_incomplete

INDICATOR={"viscosity":1.,"young":100.,"poisson":.3,"traction_scale_pa":1.,
           "velocity_scale_m_s":.01,"length_scale_m":1.,"theta":.5}


class FsiCycleTests(unittest.TestCase):
    def test_selection_accept_reject_failure_and_pareto(self):
        def row(total,interface,n):
            return {"status":"completed","cells":n,"indicator":{"settings":INDICATOR,
                    "estimator":"test","eta_squared":[total],"components":{"interface_traction":interface},
                    "per_region_eta_squared":{"10":.6*total,"20":.4*total},
                    "max_interface_displacement_jump_m":0.,"max_interface_velocity_jump_m_s":0.,
                    "min_fluid_J":1.,"min_solid_J":1.}}
        base=row(1.,.5,100)
        results,front,selected=_selection(base,{"better":row(.5,.3,130),"smaller":row(.7,.4,110),
                       "dominated":row(.8,.4,120),"bad":row(.4,.6,120),
                       "crash":{"status":"failed","reason":"test timeout"}},{})
        self.assertEqual(front,["better","smaller"])
        self.assertEqual(selected,"better")
        self.assertEqual(results["bad"]["status"],"rejected")
        self.assertEqual(results["crash"]["status"],"failed")
        self.assertEqual(_selection(base,{"bad":row(.4,.6,120)}, {})[2],"baseline")

    def test_accepted_history_and_invalid_clocks(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"solve.log").write_text("fsi_step=4 time=0.008 accepted_dt=0.002 time_order=2\n"
                                           "fsi_step=5 time=0.01 accepted_dt=0.002 time_order=2\nstatus=success\n")
            path=root/"solution_restart3.csv"
            header="step,time,accepted_dt,time_order,stage_mass_residual,stage_min_fluid_j,stage_min_solid_j,endpoint_min_fluid_j,endpoint_min_solid_j\n"
            row1="4,0.008,0.002,2,1e-14,1,1,1,1\n";row2="5,0.01,0.002,2,1e-14,1,1,1,1\n"
            path.write_text(header+row1+row2)
            self.assertEqual(_history(root,3,5,.002,.006,1e-9,"bdf2")["clock"],[[4,.008,.002],[5,.01,.002]])
            path.write_text(header+row1+row2.replace("0.01","0.011"))
            with self.assertRaisesRegex(ValueError,"clock"):_history(root,3,5,.002,.006,1e-9,"bdf2")
            path.write_text(header+row1+row2.replace("1e-14","1e-3"))
            with self.assertRaisesRegex(ValueError,"mass"):_history(root,3,5,.002,.006,1e-9,"bdf2")

    def test_strict_plan_and_preserve_incomplete(self):
        cfg={"stop_steps":[5,7],"strategies":[{"name":"a","refine":{"max_edges":4}}],
             "max_cells":2000,"indicator":INDICATOR,"policy":{}}
        self.assertEqual(settings(cfg)["strategies"][0]["scope"],"all")
        for stops in ([7,5],[5,5],[True],[]):
            with self.assertRaises(ValueError):settings({**cfg,"stop_steps":stops})
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/"attempt";folder.mkdir();(folder/"log").write_text("incomplete")
            _archive_incomplete(folder)
            self.assertFalse(folder.exists())
            self.assertEqual((folder.parent/".incomplete"/"attempt-00001"/"log").read_text(),"incomplete")
