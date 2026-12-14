"""Reference-Tet4 solid momentum and BE/BDF2 kinematics audit.

Uncondensed physical rows for constant material, no external solid loads or
wall supports. The pinned conforming FSI case uses compressible Neo-Hookean.
Shared interface equilibrium requires separate fluid and ALE contributions.
"""
import numpy as np

from .stabilized_continuity import _array, _positive, bdf_rate


def _geometry(reference, cells):
    X = _array(reference, 'solid reference coordinates')
    t = np.asarray(cells)
    if (X.ndim != 2 or X.shape[1:] != (3,) or not len(X)
            or t.ndim != 2 or t.shape[1:] != (4,) or not len(t)
            or t.dtype.kind not in 'iu' or t.min() < 0 or t.max() >= len(X)
            or len(np.unique(t)) != len(X)):
        raise ValueError('invalid solid Tet4 geometry')
    E = X[t[:,1:]]-X[t[:,:1]]
    V = np.linalg.det(E)/6
    if not np.isfinite(V).all() or np.any(V <= 0):
        raise ValueError('nonpositive solid reference volume')
    g = np.linalg.inv(E).transpose(0,2,1)
    g = np.concatenate((-g.sum(axis=1,keepdims=True),g),axis=1)
    return X,t,V,g


def solid_rows(reference, cells, displacement, velocity, acceleration,
               *, young, poisson, density, law='neo_hookean'):
    """Reference inertia and internal force; return physical rows and cell data.

    Displacement and acceleration are independent inputs. The caller must
    supply the actual time map, and must not interpret the uncondensed
    shared solid rows as complete coupled residuals.
    """
    X,t,V,g = _geometry(reference,cells)
    d,v,a = (_array(q,k) for q,k in ((displacement,'solid displacement'),
                                     (velocity,'solid velocity'),(acceleration,'solid acceleration')))
    if any(q.shape != X.shape for q in (d,v,a)):
        raise ValueError('invalid solid nodal shapes')
    E = _positive(young,'Young modulus');rho = _positive(density,'solid density')
    nu = _array(poisson,'Poisson ratio')
    if nu.shape != () or not -1 < nu < .5 or law not in ('linear','neo_hookean'):
        raise ValueError('unsupported solid law or Poisson ratio')
    mu = E/(2*(1+float(nu)));lam = E*float(nu)/((1+float(nu))*(1-2*float(nu)))
    H = np.einsum('eai,eaj->eij',d[t]-d[t[:,:1]],g)
    F = np.eye(3)+H
    # Compute det(I+H)-1 without subtracting two near-unit determinants.
    tr = np.trace(H,axis1=1,axis2=2)
    nonlinear = (H[:,0,0]*H[:,1,1]-H[:,0,1]*H[:,1,0]
                 +H[:,0,0]*H[:,2,2]-H[:,0,2]*H[:,2,0]
                 +H[:,1,1]*H[:,2,2]-H[:,1,2]*H[:,2,1]+np.linalg.det(H))
    small = np.max(np.abs(H),axis=(1,2)) < .5
    dv = tr+nonlinear
    J = np.where(small,1+dv,np.linalg.det(F))
    if not np.isfinite(J).all() or np.any(J <= 0):
        raise ValueError('nonpositive solid deformation Jacobian')
    if law == 'linear':
        P = mu*(H+H.transpose(0,2,1))+lam*tr[:,None,None]*np.eye(3)
    else:
        FiT = np.linalg.inv(F).transpose(0,2,1)
        logJ = np.log(J);logJ[small] = np.log1p(dv[small])
        P = mu*F+(lam*logJ-mu)[:,None,None]*FiT
        # Stable form F^-T [mu (C-I) + lambda log(J) I].
        hs = H[small]
        strain = hs+hs.transpose(0,2,1)+hs.transpose(0,2,1)@hs
        P[small] = FiT[small]@(mu*strain+lam*logJ[small,None,None]*np.eye(3))
    def assemble(q):
        out = np.zeros_like(X)
        np.add.at(out,t.ravel(),q.reshape(-1,3))
        return out
    internal = assemble(V[:,None,None]*np.einsum('eij,eaj->eai',P,g))
    at = a[t];vt = v[t]
    inertia = assemble((rho*V/20)[:,None,None]*(at+at.sum(axis=1,keepdims=True)))
    kinetic = rho*V/40*(np.sum(vt*vt,axis=(1,2))+np.sum(vt.sum(axis=1)**2,axis=1))
    result = dict(internal=internal,inertia=inertia,residual=internal+inertia,
                  cell_reference_volume=V,cell_J=J,first_piola=P,cell_kinetic_energy=kinetic)
    if any(not np.isfinite(q).all() for q in result.values()):
        raise ValueError('nonfinite solid rows')
    return result


def history_rows(reference,cells,displacement,velocity,accepted_displacement,
                 accepted_velocity,dt,*,older_displacement=None,older_velocity=None,
                 previous_dt=0.,young,poisson,density,law='neo_hookean'):
    """Evaluate physical solid rows and audit d_dot=v using genuine histories."""
    dr,order = bdf_rate(displacement,accepted_displacement,dt,
                       older=older_displacement,previous_dt=previous_dt)
    acc,other = bdf_rate(velocity,accepted_velocity,dt,
                        older=older_velocity,previous_dt=previous_dt)
    if order != other:
        raise ValueError('solid history order differs')
    rows = solid_rows(reference,cells,displacement,velocity,acc,
                      young=young,poisson=poisson,density=density,law=law)
    rows.update(displacement_rate=dr,acceleration=acc,
                kinematic_residual=dr-_array(velocity,'solid velocity'),time_order=order)
    return rows
