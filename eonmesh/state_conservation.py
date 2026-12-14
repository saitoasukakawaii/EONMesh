"""Exact nested reference/current configuration integral diagnostics.

For constant-density Newtonian fluid and compressible logarithmic
Neo-Hookean solid with affine Tet4 displacement and P1 velocity.
The result is an audit of identical FE functions, not a discrete energy
balance or a general nonnested conservative remap.
"""
import numpy as np
from .config import number
from .quality import analyze


def integrals(points,cells,regions,physical,solid_displacement,*,fluid_density,solid_density,young,poisson):
    rho=number(fluid_density,"fluid_density");rs=number(solid_density,"solid_density")
    E=number(young,"young");nu=number(poisson,"poisson",positive=False)
    if not -1<nu<.5:raise ValueError("invalid Poisson ratio")
    p,t,r=np.asarray(points),np.asarray(cells),np.asarray(regions)
    x=np.asarray(physical,float);d=np.asarray(solid_displacement,float)
    if x.shape!=(len(p),10) or d.shape!=(len(p),3) or not np.isfinite(x).all() or not np.isfinite(d).all():
        raise ValueError("invalid native physical state")
    a=analyze(p,t,r)
    report={}
    for tag,label,displacement,velocity,density in ((10,"fluid",x[:,4:7],x[:,:3],rho),(20,"solid",d,x[:,7:10],rs)):
        mask=r==tag
        if not np.any(mask):raise ValueError("both material domains required")
        c=t[mask];xyz=p[c];u=displacement[c]
        G=np.linalg.solve(xyz[:,1:]-xyz[:,:1],u[:,1:]-u[:,:1]).transpose(0,2,1)
        F=np.eye(3)+G;J=np.linalg.det(F)
        if not np.isfinite(J).all() or np.any(J<=0):raise ValueError("nonpositive deformation Jacobian")
        V=a.volumes[mask];cur=V*J;w=cur if tag==10 else V
        v=velocity[c]
        # Exact integral mean of v^2 on a tetrahedron; P1 mass matrix.
        speed2=(np.sum(v*v,axis=(1,2))+np.sum(v.sum(axis=1)**2,axis=1))/20
        row={"reference_volume":float(V.sum()),"current_volume":float(cur.sum()),
             "mass":float(density*w.sum()),"momentum":(density*(w@v.mean(axis=1))).tolist(),
             "kinetic_energy":float(.5*density*(w@speed2)),"min_J":float(J.min())}
        if tag==20:
            mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu));logJ=np.log(J)
            W=.5*mu*(np.sum(F*F,axis=(1,2))-3)-mu*logJ+.5*lam*logJ**2
            row["strain_energy"]=float(V@W)
        report[label]=row
    return report


def compare(before,after,*,relative_tolerance=1e-9,absolute_tolerance=1e-12):
    rel=number(relative_tolerance,"relative_tolerance")
    absolute=number(absolute_tolerance,"absolute_tolerance")
    errors={}
    for domain in ("fluid","solid"):
        errors[domain]={}
        for key,value in before[domain].items():
            if key=="min_J":continue
            a,b=np.asarray(value),np.asarray(after[domain][key])
            error=np.abs(b-a)
            if not np.isfinite(error).all() or np.any(error>absolute+rel*np.abs(a)):
                raise ValueError(f"nested physical integral changed: {domain}/{key}")
            errors[domain][key]=error.tolist()
    return {"before":before,"after":after,"absolute_errors":errors,
            "scope":"exact nested P1 kinematics and reference/current volume integrals, not nonnested ALE remap"}
