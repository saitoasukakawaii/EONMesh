"""MOPT-33C sparse KKT parity, including rank-deficient constraint rows."""
import os
import unittest
from importlib.util import find_spec

import numpy as np

from eonmesh import fsi_sparse_kkt


@unittest.skipUnless(find_spec("scipy"),"install eonmesh[dissection]")
class SparseKkt(unittest.TestCase):
    def _check(self,backend):
        from scipy.sparse import diags,eye,vstack,csr_matrix
        n=1500
        A=diags(np.linspace(1.,2.,n),format="csr")
        I=eye(n,format="csr")
        C=vstack((I,I[:100],csr_matrix((1,n))),format="csr")
        exact=np.sin(np.arange(n))
        h=C@exact
        delta,multipliers=fsi_sparse_kkt.solve(A,C,h,backend)
        np.testing.assert_allclose(delta,exact,rtol=0,atol=1e-10)
        self.assertLess(float(np.max(np.abs(C@delta-h))),1e-10)
        self.assertLess(float(np.max(np.abs(A@delta+C.T@multipliers))),1e-10)

    def test_scipy_rank_deficient_sparse(self):
        self._check("scipy-minres")

    def test_petsc_rank_deficient_sparse(self):
        if find_spec("petsc4py") is None:
            if os.environ.get("EONMESH_REQUIRE_PETSC")=="1":
                self.fail("PETSc required but petsc4py is missing")
            self.skipTest("optional petsc4py runtime not installed")
        self._check("petsc-minres")


if __name__=="__main__":
    unittest.main()
