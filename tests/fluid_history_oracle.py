"""Independent degree-two quadrature of the fixed-tau physical fluid rows."""
import numpy as np


def quadrature_rows(reference,cells,layers,faces,tags,loads,dt,previous_dt,*,density,viscosity,tau):
    X,t,q=np.asarray(reference),np.asarray(cells),np.asarray(layers)
    x=X+q[0,:,4:7]
    a=1/dt+1/(dt+previous_dt);g=dt/(previous_dt*(dt+previous_dt))
    rate=a*(q[0]-q[1])-g*(q[1]-q[2])
    mom=np.zeros_like(x);p_row=np.zeros(len(x));coefs=np.broadcast_to(tau,(len(t),))
    # Symmetric 4-point tetrahedron rule, exact through degree two.
    l=(5-np.sqrt(5))/20;h=1-3*l
    shape=np.full((4,4),l);np.fill_diagonal(shape,h)
    for c,k in zip(t,coefs):
        E=(x[c[1:]]-x[c[0]]).T;V=np.linalg.det(E)/6
        grad=np.linalg.solve(E,np.eye(3));grad=np.vstack((-grad.sum(0),grad))
        G=q[0,c,:3].T@grad;gp=q[0,c,3]@grad
        stress=viscosity*(G+G.T)
        for N in shape:
            u=N@q[0,c,:3];w=N@rate[c,4:7];ud=N@rate[c,:3]
            pressure=N@q[0,c,3];transport=density*(u-w)
            m=density*ud+G@transport;strong=m+gp
            for j,node in enumerate(c):
                mom[node]+=V/4*(stress@grad[j]+N[j]*m-pressure*grad[j]+k*(grad[j]@transport)*strong)
                p_row[node]+=V/4*(N[j]*np.trace(G)+k*(grad[j]@strong))
    # Recompute outward orientation from the sole adjacent fluid cell,
    # rather than sharing the production oriented-face lookup.
    for face,tag in zip(faces,tags):
        if int(tag) not in loads:continue
        owners=t[np.all(np.stack([np.any(t==j,axis=1) for j in face],axis=1),axis=1)]
        if len(owners)!=1:raise ValueError('natural face owner differs')
        opposite=int(np.setdiff1d(owners[0],face)[0]);a,b,c=x[face]
        normal=np.cross(b-a,c-a)/2
        if normal@(x[opposite]-a)>0:normal=-normal
        mom[face]+=float(loads[int(tag)])*normal/3
    return mom,p_row,rate
