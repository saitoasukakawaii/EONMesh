import unittest
from eonmesh.distributed_rebalance import _evaluate_candidate,settings
from eonmesh.distributed_refine import settings as refinement_settings


class SelectionTests(unittest.TestCase):
    def test_cut_and_migration_gates(self):
        base={"loads":[300,100],"cells":[100,100],"cut_faces":20,"migrated_cells":0}
        cfg=settings({"selection":{"max_cut_growth":.1,"max_migration_fraction":.5}})["selection"]
        good={"loads":[200,200],"cells":[75,125],"cut_faces":21,"migrated_cells":25}
        self.assertTrue(_evaluate_candidate(base,good,cfg)["eligible"])
        for key,value,reason in (("cut_faces",23,"cut_growth"),
                ("migrated_cells",101,"migration_budget"),("loads",[300,100],"peak_reduction"),
                ("cells",[0,200],"empty_rank")):
            bad={**good,key:value}
            self.assertIn(reason,_evaluate_candidate(base,bad,cfg)["reasons"])
        self.assertFalse(_evaluate_candidate(base,base,cfg)["eligible"])

    def test_round_budget_and_default(self):
        self.assertEqual(refinement_settings({})["max_rounds"],1)
        self.assertEqual(refinement_settings({"max_rounds":32})["max_rounds"],32)
        for rounds in (0,-1,True,257,1.5):
            with self.assertRaises(ValueError):refinement_settings({"max_rounds":rounds})
