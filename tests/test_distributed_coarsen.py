import unittest
from eonmesh.distributed_coarsen import settings

class CoarsenTests(unittest.TestCase):
    def test_selection(self):
        x={"source_refinement_sha256":"a"*64}
        self.assertEqual(settings({**x,"remove_midpoint_ids":[8,6]})["remove_midpoint_ids"],[6,8])
        self.assertTrue(settings({**x,"remove_all":True})["remove_all"])
        for y in ({},{"remove_all":False},{"remove_all":True,"remove_midpoint_ids":[5]},
                  {"remove_midpoint_ids":[5,5]},{"remove_midpoint_ids":[True]}):
            with self.assertRaises(ValueError):settings({**x,**y})
