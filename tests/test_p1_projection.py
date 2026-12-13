"""Independent manufactured and common-refinement P1 projection oracles."""
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from eonmesh import bundle,p1_projection as p1
from eonmesh.config import load_json
from eonmesh.quality import analyze


def split(f):
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[f,0.,0.]])
    t=np.array([[0,4,2,3],[4,1,2,3]])
    return x,t,np.full(2,10)


def dual(f,g):
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,-1.],
                [0.,0.,f],[0.,0.,-g]])
    t=np.array([[0,1,2,5],[5,1,2,3],[0,2,1,6],[6,2,1,4]])
    return x,t,np.array([10,10,20,20])


def basis(p,f):
    """Independent global source/target shape functions on the split unit tet."""
    x,y,z=p
    edge=1-y-z
    if x<=f*edge:
        a=x/f
        return np.array([edge-a,0.,y,z,a])
    a=(x-f*edge)/(1-f)
    return np.array([0.,a,y,z,edge-a])


def oracle(values, fixed=None):
    # Exact degree-two quadrature on a known conforming common refinement.
    # This reference uses neither the production hull nor cross-mass routine.
    x=np.array([[0.,0.,0.],[.4,0.,0.],[.6,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    M=np.zeros((5,5));B=np.zeros((5,5))
    a=(5+3*np.sqrt(5))/20
    b=(5-np.sqrt(5))/20
    for i in range(3):
        t=x[[i,i+1,4,5]]
        vol=(x[i+1,0]-x[i,0])/6
        for j in range(4):
            bary=np.full(4,b);bary[j]=a
            p=bary@t
            L,R=basis(p,.4),basis(p,.6)
            M+=vol/4*np.outer(R,R)
            B+=vol/4*np.outer(R,L)
    rhs=B@values
    if fixed is None:
        return np.linalg.solve(M,rhs)
    ids,g=fixed
    free=np.setdiff1d(np.arange(5),ids)
    C=M.sum(axis=0)
    required=B.sum(axis=0)@values-C[ids]@g
    mat=np.block([[M[np.ix_(free,free)],C[free,None]],
                  [C[None,free],np.zeros((1,1))]])
    v=np.empty(5);v[ids]=g
    v[free]=np.linalg.solve(mat,np.r_[rhs[free]-M[np.ix_(free,ids)]@g,required])[:-1]
    return v


@unittest.skipUnless(find_spec("scipy"),"install eonmesh[dissection]")
class P1Projection(unittest.TestCase):
    def test_identical_tetra_mass(self):
        x=split(.4)[0][:4]
        expected=(np.eye(4)+np.ones((4,4)))/120
        np.testing.assert_allclose(p1.cross_mass(x,x),expected,rtol=1e-13,atol=1e-15)
        np.testing.assert_array_equal(p1.cross_mass(x,x+[2.,0,0]),np.zeros((4,4)))

    def test_nonnested_affine_and_independent_nonaffine_oracle(self):
        old,new=split(.4),split(.6)
        a,b=old[0],new[0]
        def field(x):
            return np.column_stack((2+x[:,0]-3*x[:,1]+4*x[:,2],np.ones(len(x))))
        y,_,report=p1.project(*old,*new,field(a))
        np.testing.assert_allclose(y,field(b),rtol=1e-12,atol=1e-12)
        self.assertLess(report["source_max_relative_first_moment_error"],1e-12)
        values=np.array([2.,8.,-3.,1.,-4.])
        y,_,_=p1.project(*old,*new,values)
        np.testing.assert_allclose(y,oracle(values),rtol=1e-12,atol=1e-12)
        ids=np.array([0,2]);g=np.array([3.,-3.])
        y,_,report=p1.project(*old,*new,values,fixed_nodes=ids,fixed_values=g)
        np.testing.assert_allclose(y,oracle(values,(ids,g)),rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(y[ids],g)
        self.assertLess(report["regional_integral_relative_error"]["10"],1e-12)

    def test_material_integrals_and_infeasible_constraints(self):
        old,new=dual(.4,.3),dual(.6,.55)
        v=np.array([2.,-3.,5.,8.,-1.,-2.,7.])
        y,lam,report=p1.project(*old,*new,v,fixed_nodes=np.array([1,2]),fixed_values=v[[1,2]])
        self.assertEqual(lam.shape,(2,1))
        for tag in (10,20):
            def integral(mesh,field):
                x,t,r=mesh
                volume=analyze(x,t,r).volumes
                return sum(volume[r==tag]*field[t[r==tag]].mean(axis=1))
            self.assertAlmostEqual(integral(old,v),integral(new,y),places=12)
            self.assertLess(report["regional_integral_relative_error"][str(tag)],1e-12)
        np.testing.assert_array_equal(y[[1,2]],v[[1,2]])
        with self.assertRaisesRegex(ValueError,"conservation|constraint"):
            p1.project(*old,*new,v,fixed_nodes=np.arange(len(new[0])),fixed_values=np.zeros(len(new[0])))
        # Prescribing every node is legal if all material constraints hold.
        y,_,_=p1.project(*old,*new,np.full(len(old[0]),2.),
                         fixed_nodes=np.arange(len(new[0])),fixed_values=np.full(len(new[0]),2.))
        np.testing.assert_array_equal(y,np.full(len(new[0]),2.))

    def test_bundle_export_and_rehashed_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            def make(name,f):
                x,t,r=split(f)
                a=analyze(x,t,r);ex=a.neighbors<0
                raw=root/(name+".npz")
                np.savez_compressed(raw,format=np.array(1),points=x,cells=t,regions=r,
                    exterior_faces=a.faces[ex],exterior_tags=np.full(ex.sum(),3))
                recipe=root/(name+".json")
                bundle._write_json(recipe,{"version":1,"units":"m",
                    "geometry":{"type":"tet_mesh","path":raw.name}})
                out=root/name;bundle.build(recipe,out)
                return out
            source,target=make("source",.4),make("target",.6)
            v=np.array([2.,8.,-3.,1.,-4.])
            field=root/"field.npy";np.save(field,v,allow_pickle=False)
            fixed=root/"fixed.npz";np.savez(fixed,nodes=np.array([0]),values=np.array([2.]))
            out=root/"projected"
            report=p1.export(source,target,field,out,fixed=fixed)
            self.assertEqual(p1.verify(source,target,field,out,fixed=fixed),report)
            result=np.load(out/"field.npy",allow_pickle=False)
            np.testing.assert_allclose(result,oracle(v,(np.array([0]),np.array([2.]))),atol=1e-12)
            result[1]+=.01
            np.save(out/"field.npy",result,allow_pickle=False)
            receipt=load_json(out/"projection.json")
            receipt["sha256"]["field.npy"]=bundle._hash(out/"field.npy")
            bundle._write_json(out/"projection.json",receipt)
            with self.assertRaisesRegex(ValueError,"stationarity|conservation"):
                p1.verify(source,target,field,out,fixed=fixed)
            with self.assertRaises(FileExistsError):
                p1.export(source,target,field,out,fixed=fixed)


if __name__=="__main__":
    unittest.main()
