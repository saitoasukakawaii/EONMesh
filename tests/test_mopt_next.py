"""MOPT-29/33/34/35 independent kernel and evidence contracts."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import conservative_transfer as transfer
from eonmesh import mixed_relocate, weighted_partition, pde_benchmark, mopt_qualification
from eonmesh import pdeopt
from eonmesh.bundle import _write_json
from eonmesh.quality import analyze


def star():
    x=np.array([[0.,0.,0.],[1.,0.,0.],[.5,np.sqrt(3)/2,0.],
                [.5,np.sqrt(3)/6,np.sqrt(2/3)],[.42,.06,.04]])
    t=np.array([[0,1,2,4],[1,0,3,4],[0,2,3,4],[2,1,3,4]])
    return x,t,np.full(4,10,dtype=int)


class MixedRelocation(unittest.TestCase):
    def test_two_layer_prisms_and_tetrahedral_cap(self):
        # Square triangulation with a center node, extruded through two
        # layers. The upper four triangular faces meet four positive tets.
        section=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[.5,.5]])
        x=np.vstack([np.column_stack((section,np.full(5,z))) for z in (0.,1.,2.)])
        x=np.vstack((x,[.5,.5,3.]))
        x[9,:2]=[.35,.46]
        triangles=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        w=np.vstack([np.column_stack((triangles+5*k,triangles+5*(k+1))) for k in (0,1)])
        t=np.column_stack((triangles+10,np.full(4,15)))
        tr=np.full(len(t),10);wr=np.full(len(w),10)
        original=x.copy()
        y,receipt=mixed_relocate.relocate(x,t,w,tr,wr,passes=3,layer_change=.4)
        np.testing.assert_array_equal(x,original)
        self.assertGreater(receipt["accepted"],0)
        self.assertGreater(receipt["wedge_min_after"],receipt["wedge_min_before"])
        self.assertLessEqual(receipt["max_relative_layer_change"],.4)
        fixed=sorted(mixed_relocate._locked(t,w,tr,wr))
        np.testing.assert_array_equal(y[fixed],x[fixed])
        # The central node on the material interface cannot move.
        tr[:]=20
        z,_=mixed_relocate.relocate(x,t,w,tr,wr)
        np.testing.assert_array_equal(z[14],x[14])
        with self.assertRaises(ValueError):
            mixed_relocate.relocate(x,t,w[:,[0,2,1,3,5,4]],tr,wr)


class ConservativeTransfer(unittest.TestCase):
    def test_nested_prolongation_and_restriction(self):
        x,t,r=star()
        y=x.copy()
        old=x[:4];coarse=np.array([[0,1,2,3]]);region=np.array([10])
        av,bv=transfer.nested_geometry(old,coarse,region,y,t,r,np.zeros(4,dtype=int))
        field=np.array([[2.,-3.,5.]])
        p=np.zeros(4,dtype=int)
        fine=transfer.prolong(field,p,av,bv)
        np.testing.assert_allclose(fine,np.repeat(field,4,axis=0))
        np.testing.assert_allclose(transfer.restrict(fine,p,av,bv),field,rtol=1e-12)
        varied=np.arange(12,dtype=float).reshape(4,3)
        a=transfer.restrict(varied,p,av,bv)
        np.testing.assert_allclose(a[0],np.sum(varied*bv[:,None],axis=0)/av[0])
        with self.assertRaisesRegex(ValueError,"coverage"):
            transfer.prolong(field,p,av,bv*.9)
        bad=r.copy();bad[0]=20
        with self.assertRaisesRegex(ValueError,"material"):
            transfer.nested_geometry(old,coarse,region,y,t,bad,p)


class WeightedPartition(unittest.TestCase):
    def test_work_balance_and_migration_budget(self):
        # Independent disjoint tetrahedra isolate load accounting from cuts.
        x=np.vstack([np.array([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[0.,0.,.5]])+[i,0.,0.]
                     for i in range(8)])
        t=np.arange(32).reshape(-1,4)
        cost=np.array([3.,3.,3.,3.,1.,1.,1.,1.])
        old=np.repeat([0,1],4)
        candidate,report=weighted_partition.propose(x,t,cost,old,2,max_migration=.5)
        self.assertTrue(report["eligible"],report)
        self.assertLess(report["candidate"]["imbalance"],report["before"]["imbalance"])
        np.testing.assert_array_equal(candidate,weighted_partition.propose(
            x,t,cost,old,2,max_migration=.5)[0])
        _,strict=weighted_partition.propose(x,t,cost,old,2,max_migration=0.)
        self.assertFalse(strict["eligible"])
        self.assertIn("migration_budget",strict["reasons"])


class Qualification(unittest.TestCase):
    def test_raw_evidence_recheck_and_tamper(self):
        x,t,r=star()
        a=analyze(x,t,r);tags=np.full(len(a.faces),3)
        y=x.copy();y[4]=x[:4].mean(axis=0)
        b=analyze(y,t,r)

        def backend(points,cells,regions,analysis,tags,cfg,threshold):
            normalized=pdeopt.settings(cfg)
            record={"protocol":1,"method":normalized["method"],
                    "ranks":normalized["ranks"],"status":"stationary_solution",
                    "accepted_steps":1,"rejected_steps":0,"linear_iterations":2,
                    "nonlinear_iterations":1,"before":pdeopt._quality(a),
                    "after":pdeopt._quality(b)}
            return y.copy(),b,{"protocol":1,"backend_sha256":"a"*64,
                               "settings":normalized,"before":a.report,"after":b.report,
                               "domains":{"fluid":record}}

        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"source";source.mkdir()
            _write_json(source/"manifest.json",{"fixture":True})
            data=(x,t,r,a,tags,None)
            out=root/"result"
            # Synthetic backend: exercises the evidence audit only, not PETSc.
            with patch.object(pde_benchmark,"_load",return_value=data), \
                 patch.object(pde_benchmark,"check"), \
                 patch.object(pdeopt,"optimize",side_effect=backend):
                pde_benchmark.benchmark(source,{"method":"laplace"},[1,2],2,
                                        out,retain_coordinates=True)
            with patch.object(mopt_qualification,"_load",return_value=data):
                report=mopt_qualification.audit(source,out)
                self.assertEqual(report["samples_rechecked"],4)
                self.assertTrue(report["geometry_rechecked"])
                self.assertFalse(report["production_fsi_qualified"])
                self.assertFalse(report["mesh_scaling_evidence_eligible"])
                self.assertIn("fewer_than_one_million_cells",report["reasons"])
                candidate=out/"coordinates-r01-s01.npy"
                candidate.write_bytes(candidate.read_bytes()+b"x")
                with self.assertRaisesRegex(ValueError,"identity mismatch"):
                    mopt_qualification.audit(source,out)


if __name__=="__main__":
    unittest.main()
