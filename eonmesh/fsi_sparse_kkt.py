"""MOPT-33C: bounded serial sparse symmetric saddle-point correction."""
import inspect
import numpy as np


def solve(A,C,h,backend):
    """Solve [A C^T; C 0][delta,lambda]=[0,h] by congruence scaling.

    Constraint rows may be dependent. No artificial diagonal is added to the
    multiplier block. The caller must audit feasibility and stationarity in
    the original unscaled system, even after successful Krylov termination.
    """
    from scipy.sparse import bmat, diags
    from scipy.sparse.linalg import minres

    n=A.shape[0]; m=C.shape[0]
    if not n:
        return np.empty(0),np.zeros(m)
    diagonal=A.diagonal()
    if not np.isfinite(diagonal).all() or np.any(diagonal<=0):
        raise ValueError("invalid sparse velocity mass diagonal")
    inv=np.sqrt(1./diagonal)
    if not np.isfinite(inv).all():
        raise ValueError("nonfinite sparse velocity scaling")
    scaled=C@diags(inv)
    norms=np.sqrt(np.asarray(scaled.multiply(scaled).sum(axis=1)).ravel())
    if not np.isfinite(norms).all():
        raise ValueError("nonfinite sparse constraint scaling")
    row_inv=np.divide(1.,norms,out=np.ones_like(norms),where=norms>0)
    if not np.isfinite(row_inv).all():
        raise ValueError("nonfinite sparse constraint inverse scaling")
    scale=np.concatenate((inv,row_inv))
    S=diags(scale)
    K=(S@bmat([[A,C.T],[C,None]],format="csr")@S).tocsr()
    K.sum_duplicates();K.eliminate_zeros();K.sort_indices()
    rhs=scale*np.concatenate((np.zeros(n),h))
    if not np.isfinite(K.data).all() or not np.isfinite(rhs).all():
        raise ValueError("nonfinite scaled sparse KKT system")
    maxiter=min(50000,max(200,10*(n+m)))
    if backend=="scipy-minres":
        # SciPy 1.10/1.11 used tol; newer releases use rtol.
        key="rtol" if "rtol" in inspect.signature(minres).parameters else "tol"
        result,info=minres(K,rhs,maxiter=maxiter,**{key:1e-13})
        if info!=0:
            raise ValueError(f"sparse MINRES failed to converge ({info})")
    elif backend=="petsc-minres":
        result=_petsc(K,rhs,maxiter)
    else:
        raise ValueError("unknown sparse KKT backend")
    out=scale*result
    if not np.isfinite(out).all():
        raise ValueError("nonfinite sparse KKT solution")
    return out[:n],out[n:]


def _petsc(K,rhs,maxiter):
    try:
        from petsc4py import PETSc
    except ImportError as exc:
        raise ValueError("petsc-minres requires a compatible petsc4py installation") from exc
    if np.dtype(PETSc.ScalarType)!=np.dtype(np.float64):
        raise ValueError("petsc-minres requires real double precision PETSc")
    if PETSc.COMM_WORLD.getSize()!=1:
        raise ValueError("petsc-minres reference backend is serial; MPI remapping is not implemented")
    if max(K.shape[0],K.nnz)>np.iinfo(PETSc.IntType).max:
        raise ValueError("sparse KKT exceeds PETSc index capacity")
    objects=[]
    try:
        mat=PETSc.Mat().createAIJ(size=K.shape,csr=(K.indptr.astype(PETSc.IntType),
            K.indices.astype(PETSc.IntType),K.data),comm=PETSc.COMM_SELF)
        objects.append(mat)
        mat.assemble()
        b=mat.createVecLeft();objects.append(b)
        x=mat.createVecRight();objects.append(x)
        b.setValues(np.arange(len(rhs),dtype=PETSc.IntType),rhs)
        b.assemble();x.set(0.)
        ksp=PETSc.KSP().create(comm=PETSc.COMM_SELF);objects.append(ksp)
        ksp.setOperators(mat);ksp.setType("minres");ksp.getPC().setType("none")
        ksp.setTolerances(rtol=1e-13,atol=1e-50,max_it=maxiter)
        ksp.solve(b,x)
        if ksp.getConvergedReason()<=0:
            raise ValueError(f"PETSc MINRES failed to converge ({ksp.getConvergedReason()})")
        return x.getArray(readonly=True).copy()
    finally:
        for obj in reversed(objects):
            obj.destroy()
