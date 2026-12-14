import unittest
from importlib.util import find_spec
import numpy as np

from eonmesh.fluid_history_feasibility import solve_history, FluidFeasibilityError


@unittest.skipUnless(find_spec('scipy'), 'requires scipy')
class FluidHistoryFeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.x=np.vstack((np.zeros(3),np.eye(3),[.25,.25,.25]))
        t=np.array([[4,1,2,3],[0,4,2,3],[0,1,4,3],[0,1,2,4]])
        c=t[0];k=len(self.x);self.x=np.vstack((self.x,self.x[c].mean(0)))
        self.t=np.vstack((t[1:],[[k,c[1],c[2],c[3]],[c[0],k,c[2],c[3]],
                                 [c[0],c[1],k,c[3]],[c[0],c[1],c[2],k]]))
        self.f=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
        self.tags=np.array([3,1,2,2]);self.cap=np.array([1,2,3])
        q=np.zeros((3,len(self.x),7));q[:,:,:3]=[.2,.1,-.05];q[:,:,3]=1.
        V=np.linalg.det(self.x[self.t[:,1:]]-self.x[self.t[:,:1]])/6
        self.req=np.tile(V@q[0,self.t,:3].mean(1),(3,2,1));self.scale=np.abs(self.req)
        self.q=q;self.controls=dict(density=1.3,viscosity=.2,tau=.05)
        self.lump=np.bincount(self.t.ravel(),weights=np.repeat(V/4,4),minlength=len(self.x))

    def solve(self,q=None,**kw):
        return solve_history(self.x,self.t,self.q if q is None else q,self.f,self.tags,{2:1.},self.cap,
                             self.req,self.scale,.15,.1,**self.controls,**kw)

    def perturbed(self):
        q=self.q.copy();d=np.array([.0003,-.0001,.0002])
        q[0,4,:3]+=d;q[0,5,:3]-=self.lump[4]/self.lump[5]*d
        q[1,4,:3]-=d/2;q[1,5,:3]+=self.lump[4]/self.lump[5]*d/2
        q[0,:,3]+=np.linspace(-.0002,.0002,len(self.x))
        return q

    def test_exact_solution_and_rank_one_integrals(self):
        a,r,rep=self.solve();np.testing.assert_array_equal(a,self.q)
        self.assertEqual(rep['integral_ranks'],[1,1,1]);self.assertEqual(len(rep['iterations']),1)
        self.assertLess(max(rep['final_row_peaks']),1e-12)

    def test_bounded_nonlinear_solve_and_immutable_fields(self):
        q=self.perturbed();before=q.copy();a,r,rep=self.solve(q)
        self.assertGreater(max(rep['initial_row_peaks']),1e-8)
        self.assertLess(max(rep['final_row_peaks']),1e-12)
        self.assertLess(max(np.ravel(rep['integral_max_relative_error'])),1e-12)
        np.testing.assert_array_equal(q,before);np.testing.assert_array_equal(a[:,:4,:3],q[:,:4,:3])
        np.testing.assert_array_equal(a[:,:,4:7],q[:,:,4:7]);np.testing.assert_array_equal(a[1:,:,3],q[1:,:,3])
        self.assertFalse(rep['native_restart_compatible'])

    def test_insufficient_radius_rejected(self):
        with self.assertRaises(FluidFeasibilityError):self.solve(self.perturbed(),radius=1e-12,max_iterations=2)

    def test_unqualified_base_rejected(self):
        q=self.q.copy();q[0,4,0]+=.01
        with self.assertRaisesRegex(ValueError,'baseline dual'):self.solve(q)

    def test_invalid_controls_rejected(self):
        for opts in ({'radius':.2},{'max_iterations':0}):
            with self.assertRaises(ValueError):self.solve(**opts)


if __name__=='__main__':unittest.main()
