"""Reference/current signed momentum constraints at fixed Tet4 geometry.

The minimum uses the consistent current mass. Rank detection acts on the
normalized free constraint rows, not their squared Schur spectrum. Both
original physical integrals are independently audited after correction.
"""
import numpy as np


def correct_dual_momentum(reference, current, cells, velocity, required, absolute_scale):
    """Return a fixed-trace minimum-mass correction for two measures.

    The (2,3) integral and absolute-scale arrays are in reference/current
    order. A dependent compatible pair is allowed; incompatible rows are
    rejected, including when there are no free nodes. No tolerance is
    relaxed to handle almost proportional measures.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    from .target_history_projection import _geometry

    X, t, V0, fixed = _geometry(reference, cells)
    x, _, V1, _ = _geometry(current, cells)
    u, req, scale = map(lambda a: np.asarray(a, dtype=float),
                        (velocity, required, absolute_scale))
    if (X.shape != x.shape or u.shape != x.shape or req.shape != (2,3)
            or scale.shape != (2,3) or not all(np.isfinite(a).all() for a in (u,req,scale))
            or np.any(scale < 0)):
        raise ValueError('invalid dual momentum inputs')
    eps = np.finfo(float).eps
    floor = 64*eps*scale.max(axis=1)[:,None]
    if np.any(np.abs(req) > scale+floor):
        raise ValueError('invalid dual source momentum scale')
    volumes = np.stack((V0,V1))
    totals = volumes.sum(axis=1)
    if not np.isfinite(totals).all() or np.any(totals <= 0):
        raise ValueError('invalid dual measure volume')
    n = len(x)
    C = np.stack([np.bincount(t.ravel(), weights=np.repeat(v/total/4,4), minlength=n)
                  for v,total in zip(volumes,totals)])
    free = np.setdiff1d(np.arange(n),fixed)
    before = volumes@u[t].mean(axis=1)
    h = (req-before)/totals[:,None]
    limit = 5e-10*scale+floor
    if not np.isfinite(h).all() or not np.isfinite(limit).all():
        raise ValueError('nonfinite dual momentum constraints')
    out = u.copy(); rank = 0; singular = np.zeros(0); cutoff = 0.
    stationarity = 0.; discarded = 0.
    if len(free):
        U,singular,Vt = np.linalg.svd(C[:,free],full_matrices=False)
        cutoff = 64*eps*max(C[:,free].shape)*float(singular[0])
        rank = int(np.count_nonzero(singular>cutoff))
        if rank:
            D = Vt[:rank]
            rhs = (U[:,:rank].T@h)/singular[:rank,None]
            discarded = float(np.max(np.abs(h-U[:,:rank]@(U[:,:rank].T@h))))
            # Solve the orthonormal-row problem, rather than squaring the
            # tiny singular value of the original two almost parallel rows.
            rows = np.broadcast_to(t[:,:,None],(len(t),4,4)).ravel()
            cols = np.broadcast_to(t[:,None,:],(len(t),4,4)).ravel()
            local = (V1/totals[1])[:,None,None]*(np.ones((4,4))+np.eye(4))/20
            M = coo_matrix((local.ravel(),(rows,cols)),shape=(n,n)).tocsr()
            A = M[free][:,free].tocsc()
            try:
                W = splu(A).solve(D.T)
                S = D@W
                lam = np.linalg.solve((S+S.T)/2,-rhs)
            except (RuntimeError,np.linalg.LinAlgError) as exc:
                raise ValueError('dual momentum factorization failed') from exc
            out[free] -= W@lam
            force = A@(out[free]-u[free]); reaction = D.T@lam
            rounding = 128*eps*(abs(A)@(np.abs(out[free])+np.abs(u[free])))
            residual = force+reaction
            bound = 5e-9*(np.abs(force)+np.abs(reaction))+rounding
            if not np.isfinite(residual).all() or np.any(np.abs(residual)>bound):
                raise ValueError('dual momentum KKT stationarity failed')
            stationarity = float(np.max(np.abs(residual)))
    if not np.isfinite(out).all() or not np.array_equal(out[fixed],u[fixed]):
        raise ValueError('invalid corrected velocity or changed trace')
    # Check the ORIGINAL signed integrals, not the transformed/SVD rows.
    after = volumes@out[t].mean(axis=1)
    error = np.abs(after-req)
    if not np.isfinite(error).all() or np.any(error>limit):
        raise ValueError('incompatible dual reference/current momentum with fixed trace')
    denom = np.where(scale>0,scale,np.maximum(scale.max(axis=1)[:,None],np.finfo(float).tiny))
    return out,dict(fixed_nodes=len(fixed),free_nodes=len(free),rank=rank,
                    singular_values=singular.tolist(),rank_cutoff=cutoff,
                    discarded_normalized_rhs_max=discarded,
                    momentum_before=before.tolist(),momentum_after=after.tolist(),
                    required_momentum=req.tolist(),absolute_scale=scale.tolist(),
                    max_relative_error_before=np.max(np.abs(before-req)/denom,axis=1).tolist(),
                    max_relative_error_after=np.max(error/denom,axis=1).tolist(),
                    max_velocity_correction=float(np.max(np.abs(out-u))),
                    max_stationarity_residual=stationarity)
