import unittest
import numpy as np
from eonmesh.pareto import select
from eonmesh.cavity import improve, oriented
from eonmesh.quality import analyze


class ParetoCavityTests(unittest.TestCase):
    def test_front_and_budget(self):
        def q(n,x,y,z):
            return {"tetrahedra":n,"mean_ratio":{"min":x,"p05":y,"mean":z}}
        reports={"small":q(10,.2,.3,.5),"fine":q(20,.4,.5,.6),
                 "dominated":q(25,.3,.4,.5),"invalid":q(1,.9,.9,.9)}
        r=select(reports,["small","fine","dominated"],{})
        self.assertEqual(r["front"],["small","fine"])
        self.assertEqual(r["dominated"],["dominated"])
        self.assertEqual(r["quality_first"],"fine")
        self.assertEqual(select(reports,["small","fine"],{"max_cells":15})["front"],["small"])

    def test_bipyramid_flip_and_protected_region(self):
        # A narrow bipyramid: the original shared broad face makes two flat
        # tetrahedra. The alternative diagonal improves the three new tets.
        p=np.array([[0.,0,0],[1.,0,0],[.5,.866,0],[.24046318,.19629248,.40305419],[.66428016,.270842,-.05577399]])
        t=oriented(p,[[0,1,2,3],[0,2,1,4]])
        r=np.full(2,10)
        old=analyze(p,t,r)
        q,s,history=improve(p,t,r,{"target":1,"min_quality":.001})
        # Also validate the inverse test on a tall bipyramid; the algorithm
        # must never change an interface, even if a flip would improve it.
        self.assertEqual(len(history),1)
        self.assertEqual(history[0]["kind"],"2-3")
        self.assertEqual(len(q),3)
        self.assertGreater(analyze(p,q,s).mean_ratio.min(),old.mean_ratio.min()+.1)
        protected=improve(p,t,np.array([10,20]),{"target":1,"min_quality":.001})
        self.assertEqual(protected[2],[])
        np.testing.assert_array_equal(protected[0],t)

    def test_actual_inverse_flip(self):
        p=np.array([[0.,0,0],[1.,0,0],[.5,.866,0],[.5,.2887,.8],[.5,.2887,-.8]])
        t=oriented(p,[[3,4,0,1],[3,4,1,2],[3,4,2,0]])
        r=np.full(3,10)
        q,s,history=improve(p,t,r,{"target":1,"min_quality":.01})
        self.assertEqual([x["kind"] for x in history],["3-2"])
        self.assertEqual(len(q),2)
        self.assertGreater(analyze(p,q,s).mean_ratio.min(),.99)
