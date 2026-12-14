"""Independent solid momentum quadrature and difference-form time map."""
import numpy as np


def quadrature_rows(reference,cells,d,v,previous_d,previous_v,dt,*,
                    older_d=None,older_v=None,previous_dt=0.,young,poisson,density):
    X,t=np.asarray(reference),np.asarray(cells)
    # Difference-form derivative, separate from the production reference map.
    alpha=1/dt;gamma=0.
    if previous_dt:
        alpha+=1/(dt+previous_dt);gamma=dt/(previous_dt*(dt+previous_dt))
    dr=alpha*(d-previous_d);acc=alpha*(v-previous_v)
    if previous_dt:
        dr-=gamma*(previous_d-older_d);acc-=gamma*(previous_v-older_v)
    l=(5-np.sqrt(5))/20;h=1-3*l
    shape=np.full((4,4),l);np.fill_diagonal(shape,h)
    mu=young/(2*(1+poisson));lam=young*poisson/((1+poisson)*(1-2*poisson))
    inertia=np.zeros_like(X);internal=np.zeros_like(X);J=[];kinetic=[]
    for c in t:
        E=(X[c[1:]]-X[c[0]]).T;V=np.linalg.det(E)/6
        g=np.linalg.solve(E,np.eye(3));g=np.vstack((-g.sum(0),g))
        F=np.eye(3)+d[c].T@g;j=np.linalg.det(F);J.append(j)
        # Direct first Piola form intentionally independent of the stable
        # near-identity implementation. Compare with an absolute roundoff bound.
        P=mu*F+(lam*np.log(j)-mu)*np.linalg.inv(F).T
        internal[c]+=V*(g@P.T)
        k=0.
        for N in shape:
            inertia[c]+=density*V/4*N[:,None]*(N@acc[c])[None,:]
            vv=N@v[c];k+=density*V/8*float(vv@vv)
        kinetic.append(k)
    return dict(inertia=inertia,internal=internal,residual=inertia+internal,
                cell_J=np.array(J),cell_kinetic_energy=np.array(kinetic),
                displacement_rate=dr,acceleration=acc)
