"""Reference-configuration FSI endpoint traction-jump indicator.

Supports conforming dual-domain Tet4, constant Newtonian viscosity and
compressible logarithmic Neo-Hookean material. This is an independently
reconstructed, explicitly scaled spatial indicator, not a certified
a posteriori estimator of the stabilized transient ALE-FSI scheme.
"""
from pathlib import Path
import numpy as np

from .bundle import _hash, _read
from .config import keys, number
from .domains import split, interface_pairs
from .estimate import mark
from .partition import _load
from .quality import analyze, _tet_face_order, _face_vertices

EDGES=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])


def settings(cfg):
    keys(cfg,("viscosity","young","poisson","traction_scale_pa",
              "velocity_scale_m_s","length_scale_m"),
         ("theta","coordinate_tolerance_m","endpoint_momentum"))
    out={k:number(cfg[k],k) for k in ("viscosity","young","traction_scale_pa",
                                     "velocity_scale_m_s","length_scale_m")}
    nu=number(cfg["poisson"],"poisson",positive=False)
    if not -1<nu<.5:raise ValueError("poisson must be in (-1,0.5)")
    theta=number(cfg.get("theta",.5),"theta")
    if theta>1:raise ValueError("theta must be in (0,1]")
    out.update(poisson=nu,theta=theta,
               coordinate_tolerance_m=number(cfg.get("coordinate_tolerance_m",1e-10),"coordinate_tolerance_m"))
    if "endpoint_momentum" in cfg:
        m=cfg["endpoint_momentum"];keys(m,("fluid_density","solid_density"))
        out["endpoint_momentum"]={k:number(m[k],k) for k in ("fluid_density","solid_density")}
    return out


def _gradient(points,cells,values):
    x=points[cells];v=values[cells]
    return np.linalg.solve(x[:,1:]-x[:,:1],v[:,1:]-v[:,:1]).transpose(0,2,1)


def solid_piola(F,young,poisson):
    """P = mu F + (lambda log J - mu) F^{-T}."""
    F=np.asarray(F,float)
    if F.shape[-2:]!=(3,3):raise ValueError("invalid solid deformation gradient")
    J=np.linalg.det(F)
    if not np.isfinite(F).all() or not np.isfinite(J).all() or np.any(J<=0):
        raise ValueError("solid deformation must have positive Jacobian")
    E=number(young,"young");nu=number(poisson,"poisson",positive=False)
    if not -1<nu<.5:raise ValueError("invalid Poisson ratio")
    mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    return mu*F+(lam*np.log(J)-mu)[...,None,None]*np.swapaxes(np.linalg.inv(F),-1,-2)


def _fluid_piola(F,gradient,viscosity):
    """Return pressure-free Piola stress and pressure coefficient."""
    J=np.linalg.det(F)
    if not np.isfinite(J).all() or np.any(J<=0):
        raise ValueError("fluid ALE deformation must have positive Jacobian")
    cofactor=J[:,None,None]*np.linalg.inv(F).transpose(0,2,1)
    shear=viscosity*(gradient+gradient.transpose(0,2,1))
    return shear@cofactor,cofactor


def _field(domain,path,displacement,tolerance,extra=()):
    """Validate and map only nodes incident to actual output Tet4 cells.

    EONSim dual-domain snapshots may contain other unused points. Match
    reference coordinates recovered from the exported displacement and
    check the exact tetrahedron connectivity after relabeling.
    """
    return _mapped_field(domain, _read(path), displacement, tolerance, extra)


def _mapped_field(domain, mesh, displacement, tolerance, extra=()):
    """Bind one serial or owner-assembled MPI snapshot to the reference domain."""
    from scipy.spatial import cKDTree

    cells=mesh.get_cells_type("tetra")
    if not len(cells):raise ValueError("FSI field has no Tet4 cells")
    ids=np.unique(cells)
    required=(displacement,"velocity")+(("pressure",) if displacement=="mesh_displacement" else ())+tuple(extra)
    if any(k not in mesh.point_data for k in required):raise ValueError("missing FSI field")
    vals={}
    for name in required:
        q=np.asarray(mesh.point_data[name],float)
        width=1 if name=="pressure" else 3
        if width==1:q=q.reshape(-1,1)
        if q.shape!=(len(mesh.points),width) or not np.isfinite(q[ids]).all():
            raise ValueError("invalid FSI nodal field "+name)
        vals[name]=q[ids]
    reference=mesh.points[ids]-vals[displacement]
    if not np.isfinite(reference).all() or len(ids)!=len(domain.points):
        raise ValueError("FSI snapshot does not cover source domain")
    distances,match=cKDTree(domain.points).query(reference,p=np.inf)
    if np.any(distances>tolerance) or len(np.unique(match))!=len(ids):
        raise ValueError("FSI snapshot reference coordinates do not match source")
    if np.any(cKDTree(domain.points).query(reference,k=2,p=np.inf)[0][:,1]<=tolerance):
        raise ValueError("ambiguous source node correspondence")
    remap=np.full(len(mesh.points),-1,dtype=np.int64);remap[ids]=match
    def canonical(t):
        t=np.sort(t,axis=1)
        return t[np.lexsort(t.T[::-1])]
    if not np.array_equal(canonical(remap[cells]),canonical(domain.cells)):
        raise ValueError("FSI snapshot connectivity differs from source")
    inv=np.argsort(match)
    return {k:v[inv] for k,v in vals.items()}


def indicators(points,cells,regions,fluid,solid,cfg):
    """Input fields indexed on common source nodes (unused domain rows ignored).

    Jump integral on every internal reference triangle uses exact P1 triangle
    mass integration of the squared traction. Normalizations are explicit.
    Optional endpoint inertia/convection; no stage or stabilization residual.
    """
    cfg=settings(cfg)
    a=analyze(points,cells,regions)
    if set(regions)!={10,20}:raise ValueError("FSI indicator needs regions 10 and 20")
    points,cells,regions=map(np.asarray,(points,cells,regions))
    f=np.flatnonzero(regions==10);s=np.flatnonzero(regions==20)
    fm=np.unique(cells[f]);sm=np.unique(cells[s])
    arrays=[]
    transient=cfg.get("endpoint_momentum")
    fextra=("mesh_velocity","fluid_algorithmic_acceleration") if transient else ()
    sextra=("algorithmic_acceleration",) if transient else ()
    for obj,names,ids in ((fluid,("mesh_displacement","velocity","pressure")+fextra,fm),
                          (solid,("displacement","velocity")+sextra,sm)):
        row={}
        for name in names:
            q=np.asarray(obj[name],float);width=1 if name=="pressure" else 3
            if width==1:q=q.reshape(-1,1)
            if q.shape!=(len(points),width) or not np.isfinite(q[ids]).all():
                raise ValueError("invalid common-node FSI field "+name)
            row[name]=q
        arrays.append(row)
    fluid,solid=arrays
    x=points.copy();x[fm]+=fluid["mesh_displacement"][fm]
    y=points.copy();y[sm]+=solid["displacement"][sm]
    # Each configuration is checked independently, not overwritten at the rim.
    Ff=np.eye(3)[None,:,:]+_gradient(points,cells[f],fluid["mesh_displacement"])
    Fs=np.eye(3)[None,:,:]+_gradient(points,cells[s],solid["displacement"])
    if np.any(np.linalg.det(Ff)<=0):raise ValueError("inverted current fluid cell")
    g=_gradient(x,cells[f],fluid["velocity"])
    S,C=_fluid_piola(Ff,g,cfg["viscosity"])
    P=solid_piola(Fs,cfg["young"],cfg["poisson"])
    stress=np.zeros((len(cells),3,3));stress[f]=S;stress[s]=P
    cof=np.zeros_like(stress);cof[f]=C
    p=fluid["pressure"].ravel()
    scale_v=float(a.volumes.sum())
    stress_scale=cfg["traction_scale_pa"];vel=cfg["velocity_scale_m_s"];L=cfg["length_scale_m"]
    eta=np.zeros(len(cells))
    div_term=a.volumes[f]/scale_v*(np.trace(g,axis1=1,axis2=2)*L/vel)**2
    eta[f]=div_term
    momentum={}
    if transient:
        # At an endpoint, P1 velocity and pressure give affine acceleration/
        # convection and a constant pressure gradient. Constant viscosity
        # and affine velocity make div(shear stress)=0 inside the cell.
        # Pull current momentum residual back by J_f. The solid reference
        # Piola stress is constant inside each affine Tet4.
        v=fluid["velocity"][cells[f]];w=fluid["mesh_velocity"][cells[f]]
        rate=fluid["fluid_algorithmic_acceleration"][cells[f]]
        gradp=_gradient(x,cells[f],fluid["pressure"])[:,0,:]
        convection=np.einsum("nij,nkj->nki",g,v-w)
        J=np.linalg.det(Ff)
        Rf=J[:,None,None]*(transient["fluid_density"]*(rate+convection)+gradp[:,None,:])
        Rs=transient["solid_density"]*solid["algorithmic_acceleration"][cells[s]]
        def squared_average(v):
            # Exact integral mean of a squared affine vector over Tet4.
            return (np.sum(v*v,axis=(1,2))+np.sum(v.sum(axis=1)**2,axis=1))/20
        def term(ids,R):
            z=points[cells[ids]]
            h=np.linalg.norm(z[:,EDGES[:,0]]-z[:,EDGES[:,1]],axis=2).max(axis=1)
            return a.volumes[ids]/scale_v*(h/stress_scale)**2*squared_average(R)
        fluid_term=term(f,Rf);solid_term=term(s,Rs)
        eta[f]+=fluid_term;eta[s]+=solid_term
        momentum={"fluid_endpoint_momentum":float(fluid_term.sum()),
                  "solid_endpoint_momentum":float(solid_term.sum())}
    order,pair=_tet_face_order(cells)
    left,right=order[:-1][pair],order[1:][pair]
    i,j=left//4,right//4
    face=_face_vertices(cells,left)
    u,v,w=points[face].transpose(1,0,2)
    normal=np.cross(v-u,w-u);area2=np.linalg.norm(normal,axis=1)
    n=normal/area2[:,None]
    h=np.maximum.reduce((np.linalg.norm(v-u,axis=1),np.linalg.norm(w-v,axis=1),np.linalg.norm(u-w,axis=1)))
    base=np.einsum("nij,nj->ni",stress[i]-stress[j],n)
    coefficient=np.einsum("nij,nj->ni",cof[i]-cof[j],n)
    # Pressure is continuous on a fluid-fluid face; the Piola coefficient
    # differs if the neighboring ALE deformation gradients differ.
    pressure=np.zeros((len(face),3))
    touches=(regions[i]==10)|(regions[j]==10)
    pressure[touches]=p[face[touches]]
    jump=base[:,None,:]-pressure[:,:,None]*coefficient[:,None,:]
    mean_squared=(np.sum(jump**2,axis=(1,2))+np.sum(jump.sum(axis=1)**2,axis=1))/12
    term=h*(area2*.5)/scale_v*mean_squared/stress_scale**2
    np.add.at(eta,i,.5*term);np.add.at(eta,j,.5*term)
    interface=regions[i]!=regions[j]
    rim=np.unique(face[interface])
    if not len(rim):raise ValueError("no conforming FSI interface")
    displacement_jump=np.linalg.norm(fluid["mesh_displacement"][rim]-solid["displacement"][rim],axis=1)
    velocity_jump=np.linalg.norm(fluid["velocity"][rim]-solid["velocity"][rim],axis=1)
    if not np.isfinite(eta).all() or np.any(eta<0):
        raise ValueError("invalid FSI indicator")
    marked=[]
    # Mark each material separately so large solid traction scales cannot
    # silently suppress all fluid refinement (or vice versa).
    for ids in (f,s):
        local=mark(eta[ids],cfg["theta"])
        marked.extend(ids[local].tolist())
    return {"eta_squared":eta.tolist(),"marked_cell_ids":[i+1 for i in marked],
            "components":{"fluid_divergence":float(div_term.sum()),
                          "fluid_interior_traction":float(term[(regions[i]==10)&(regions[j]==10)].sum()),
                          "solid_interior_traction":float(term[(regions[i]==20)&(regions[j]==20)].sum()),
                          "interface_traction":float(term[interface].sum()),**momentum},
            "max_interface_displacement_jump_m":float(displacement_jump.max()),
            "max_interface_velocity_jump_m_s":float(velocity_jump.max()),
            "min_fluid_J":float(np.linalg.det(Ff).min()),"min_solid_J":float(np.linalg.det(Fs).min()),
            "per_region_eta_squared":{str(k):float(eta[regions==k].sum()) for k in (10,20)}}


def estimate_fsi(source,fluid_path,solid_path,config):
    source=Path(source);fluid_path=Path(fluid_path);solid_path=Path(solid_path)
    cfg=settings(config);identity=_hash(source/"manifest.json")
    hashes=[_hash(x) for x in (fluid_path,solid_path)]
    p,t,r,a,tags,anatomy=_load(source)
    if anatomy is not None or (source/"prisms.json").exists():
        raise ValueError("FSI indicator currently supports pure Tet4 without anatomical metadata")
    domains=split(p,t,r,a,tags)
    if len(domains)!=2:raise ValueError("FSI source must have two domains")
    interface_pairs(*domains)
    fields=[]
    for domain,path,disp in zip(domains,(fluid_path,solid_path),("mesh_displacement","displacement")):
        extra=()
        if "endpoint_momentum" in cfg:
            extra=("mesh_velocity","fluid_algorithmic_acceleration") if disp=="mesh_displacement" else ("algorithmic_acceleration",)
        local=_field(domain,path,disp,cfg["coordinate_tolerance_m"],extra)
        global_fields={}
        for name,value in local.items():
            z=np.full((len(p),value.shape[1]),np.nan)
            z[domain.global_ids]=value
            global_fields[name]=z
        fields.append(global_fields)
    result=indicators(p,t,r,*fields,cfg)
    if [_hash(x) for x in (fluid_path,solid_path)]!=hashes or _hash(source/"manifest.json")!=identity:
        raise ValueError("source or solution snapshot changed during estimation")
    return {"format":1,"estimator":("exploratory-FSI-endpoint-reference-momentum-traction" if "endpoint_momentum" in cfg else "exploratory-FSI-endpoint-reference-traction-jump"),
            "source_manifest_sha256":identity,"fluid_sha256":hashes[0],"solid_sha256":hashes[1],
            "settings":cfg,"scope":"not a certified transient ALE-FSI residual or error bound",**result}
