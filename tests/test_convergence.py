import unittest
from eonmesh.convergence import assess,qoi_comparison


class ConvergenceTests(unittest.TestCase):
    def test_orders_and_qoi(self):
        levels=[{"h":1/n,"tetrahedra":6*n**3,"l2_error":1/n**2,
                 "h1_error":1/n,"solve_seconds":.1*n,"qoi":1+1/n} for n in (2,4,8)]
        r=assess(levels)
        self.assertTrue(r["passed"])
        self.assertAlmostEqual(r["levels"][-1]["l2_order"],2)
        self.assertAlmostEqual(qoi_comparison(levels,["qoi"])["levels"][0]["absolute_difference_to_finest"]["qoi"],.375)
        levels[-1]["l2_error"]=.2
        self.assertFalse(assess(levels)["passed"])
