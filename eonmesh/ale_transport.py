"""Offline Tet4 face-flux audit and passive transport for a fixed ALE topology.

No recovered quantity is fed back to the momentum solve. Interior changes
minimize sum(delta_f**2 / weight_f) subject to finite-volume balance. The
original port data are immutable. Incompatible global residuals are never
discarded: each cell retains its reference-volume fraction of their sum.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def dot(a,b):
    return np.einsum("ij,ij->i",a,b)


def area(p):
    return .5*np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])


def volumes(p,cells):
    a,b,c,d=p[cells].transpose(1,0,2)
    v=dot(b-a,np.cross(c-a,d-a))/6
    if not np.isfinite(v).all() or np.min(v)<=0:
        raise ValueError("inverted or invalid tetrahedron")
    return v


class FaceBalance:
    """Oriented faces, outward from cell i and inward to j, j=-1 on boundary."""

    def __init__(self,points,cells,*,weights="area_over_distance"):
        p=np.asarray(points,float)
        t=np.asarray(cells)
        if (p.ndim!=2 or p.shape[1]!=3 or t.ndim!=2 or t.shape[1]!=4 or
            not len(t) or t.dtype.kind not in "iu" or t.min()<0 or t.max()>=len(p) or
            len(np.unique(np.sort(t,axis=1),axis=0))!=len(t)):
            raise ValueError("invalid Tet4 connectivity")
        self.t=t.copy()
        self.nnode=len(p)
        v=volumes(p,t)
        self.share=v/v.sum()
        f=t[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)
        _,k,mapping,count=np.unique(np.sort(f,axis=1),axis=0,return_index=True,
                                     return_inverse=True,return_counts=True)
        if np.any(count>2):
            raise ValueError("nonmanifold face")
        last=np.full(len(k),-1)
        np.maximum.at(last,mapping.ravel(),np.arange(len(f)))
        self.i=k//4
        self.j=np.where(count==2,last//4,-1)
        self.face=f[k].copy()
        self.inner=np.flatnonzero(self.j>=0)
        self.boundary=np.flatnonzero(self.j<0)
        a,b=self.i[self.inner],self.j[self.inner]
        av=area(p[self.face])
        centers=p[t].mean(axis=1)
        if np.any(dot(av[self.inner],centers[b]-centers[a])<=0):
            raise ValueError("inconsistent internal orientation")
        if weights=="area_over_distance":
            w=np.linalg.norm(av[self.inner],axis=1)/np.linalg.norm(centers[b]-centers[a],axis=1)
        elif weights=="uniform":
            w=np.ones(len(a))
        else:
            raise ValueError("unknown face norm")
        self.weights=w
        self.incidence=sparse.csc_matrix((np.r_[np.ones(len(a)),-np.ones(len(a))],
             (np.r_[a,b],np.tile(np.arange(len(a)),2))),shape=(len(t),len(a)))
        graph=self.incidence@sparse.diags(w)@self.incidence.T
        if sparse.csgraph.connected_components(graph,return_labels=False)!=1:
            raise ValueError("expected one face-connected lumen complex")
        self.solve=splu(graph[1:,1:].tocsc()).solve if len(t)>1 else None

    def geometry(self,old,new,velocity,dt):
        x,y,u=map(lambda a:np.asarray(a,float),(old,new,velocity))
        if (any(a.shape!=(self.nnode,3) or not np.isfinite(a).all() for a in (x,y,u)) or
                not np.isfinite(dt) or dt<=0):
            raise ValueError("invalid moving grid or time step")
        before,after=volumes(x,self.t),volumes(y,self.t)
        new_area=area(y[self.face])
        w=(y-x)[self.face].mean(axis=1)
        # BE oriented exchange and exact swept volume under a linear
        # trajectory are distinct quantities, even for a fitted wall.
        relative=dot(new_area,dt*u[self.face].mean(axis=1)-w)
        swept=dot(w,(area(x[self.face])+4*area(((x+y)/2)[self.face])+new_area)/6)
        if np.max(abs(self.net(swept)-(after-before)))>5.e-12*max(before.max(),after.max()):
            raise ValueError("swept-volume geometry check failed")
        return before,after,relative,swept

    def net(self,q):
        return (np.bincount(self.i,weights=q,minlength=len(self.t))-
                np.bincount(self.j[self.inner],weights=q[self.inner],minlength=len(self.t)))

    def recover(self,before,after,raw):
        raw=np.asarray(raw,float)
        if (raw.shape!=self.i.shape or before.shape!=self.share.shape or after.shape!=before.shape
                or not np.isfinite(raw).all() or not np.isfinite([before,after]).all()
                or min(before.min(),after.min())<=0):
            raise ValueError("invalid step volumes")
        defect=after-before+self.net(raw)
        global_error=defect.sum()
        target=self.share*global_error
        corrected=raw.copy()
        if self.solve is not None:
            psi=np.r_[0.,self.solve((target-defect)[1:])]
            corrected[self.inner]+=self.weights*(self.incidence.T@psi)
        if not np.isfinite(corrected).all() or np.max(abs(after-before+self.net(corrected)-target))>1.e-10*max(
                after.max(),before.max(),np.max(abs(raw))):
            raise ValueError("face balance projection failed")
        return corrected,defect,global_error

    def section_matrix(self,records):
        index={tuple(sorted(row)):k for k,row in enumerate(self.face)}
        a,b,c=[],[],[]
        seen=set()
        for face,opposite,section in records:
            key=tuple(sorted(face))
            k=index[key]
            if k in seen or opposite in key or not 0<=section<4096:
                raise ValueError("invalid or repeated integration face")
            seen.add(k)
            if opposite in self.t[self.i[k]]:
                sign=1
            elif self.j[k]>=0 and opposite in self.t[self.j[k]]:
                sign=-1
            else:
                raise ValueError("missing section owner")
            a.append(section)
            b.append(k)
            c.append(sign)
        if not a:
            raise ValueError("no integration sections")
        return sparse.csr_matrix((c,(a,b)),shape=(max(a)+1,len(self.face)))

    def transport(self,after,flux):
        """Implicit upwind tracer solve. All external inflows carry no tracer."""
        a,b=self.i[self.inner],self.j[self.inner]
        q=flux[self.inner]
        donor=np.where(q>=0,a,b)
        lost=np.bincount(self.i[self.boundary],weights=flux[self.boundary].clip(min=0),minlength=len(self.t))
        matrix=sparse.diags(after+lost)+sparse.csc_matrix((np.r_[q,-q],(np.r_[a,b],np.tile(donor,2))),
                                                          shape=(len(self.t),len(self.t)))
        return splu(matrix.tocsc()).solve, lost


def pulse_washout(domain,initial,steps,dt,*,periods=100):
    """Repeat one accepted cycle. Stop after 90% FL clearance or right-censor."""
    marked=np.asarray(initial,bool)
    if marked.shape!=domain.share.shape or not marked.any() or not steps or dt<=0 or periods<1:
        raise ValueError("invalid tracer initial state")
    # Use the preceding cycle's end as the initial geometry. The last frame of
    # each replay is exactly that same geometry, with no tracer reset.
    mass=steps[-1][0]*marked
    original=mass.sum()
    stages=[(after,*domain.transport(after,q)) for after,q in steps]
    previous=1.
    events={}
    history=[]
    worst=outflow=0.
    maximum=1.
    for k in range(periods*len(steps)):
        after,solve,lost=stages[k%len(stages)]
        u=solve(mass)
        if not np.isfinite(u).all() or u.min()<-1.e-10:
            raise ValueError("negative or nonfinite tracer")
        maximum=max(maximum,float(u.max()))
        mass=u*after
        outflow+=np.dot(lost,u)
        worst=max(worst,abs(mass.sum()+outflow-original)/original)
        remaining=mass[marked].sum()/original
        for key,level in (("half_s",.5),("ninety_percent_removed_s",.1)):
            if key not in events and remaining<=level<previous:
                events[key]=float((k+(previous-level)/(previous-remaining))*dt)
        if (k+1)%len(steps)==0:
            history.append([float((k+1)*dt),float(remaining),float(mass.sum()/original)])
            if len(events)==2:
                break
        previous=remaining
    if worst>1.e-9:
        raise ValueError("tracer inventory not conserved")
    return {**events,"max_relative_tracer_defect":float(worst),"peak_concentration":maximum,
            "end_s":float((k+1)*dt),"right_censored":len(events)!=2,
            "history_t_FL_total":history}
