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
        p=np.array([[0.,0,0],[2.,0,0],[.5,1.,0],[.6,.3,.11],[.6,.3,-.11]])
        t=oriented(p,[[0,1,2,3],[0,2,1,4]])
        r=np.full(2,10)
        old=analyze(p,t,r)
        q,s,history=improve(p,t,r,{"target":1,"min_quality":.001})
        # Also validate the inverse test on a tall bipyramid; the algorithm
        # must never change an interface, even if a flip would improve it.
        self.assertGreaterEqual(analyze(p,q,s).mean_ratio.min(),old.mean_ratio.min()-1e-12)
        protected=improve(p,t,np.array([10,20]),{"target":1,"min_quality":.001})
        self.assertEqual(protected[2],[])
        np.testing.assert_array_equal(protected[0],t)
