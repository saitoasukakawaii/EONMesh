"""Fixed-geometry discrete initial stress for a conforming pressurized Tet4 wall.

The linear elastic auxiliary problem selects one equilibrium stress from many.
Only the stress is transferred. No displacement from this solve is applied to
the mesh. The pressure datum is the surrounding medium (SI units).
"""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path

import meshio
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()


def read_mesh(path):
    with redirect_stdout(io.StringIO()):
        m = meshio.read(path)
    p = m.points
    tet = m.get_cells_type("tetra")
    tri = m.get_cells_type("triangle")
    tags = m.get_cell_data("gmsh:physical","triangle")
    if (not len(tet) or not len(tri) or set(m.cells_dict) != {"triangle","tetra"}
            or len(np.unique(tet)) != len(p) or not np.isfinite(p).all()):
        raise ValueError("a compact physical Tet4 mesh is required")
    return p, tet, tri, tags


def geometry(p,tet):
    x = p[tet]
    edges = x[:,1:]-x[:,:1]
    vol = np.linalg.det(edges)/6
    if np.any(vol<=0) or not np.isfinite(vol).all():
        raise ValueError("invalid orientation or degenerate tetrahedron")
    grad = np.linalg.inv(edges).transpose(0,2,1)
    grad = np.concatenate([-grad.sum(axis=1,keepdims=True),grad],axis=1)
    return vol,grad


def surface_area_vectors(p,tet,faces):
    """True outward area vectors independent of input boundary node order."""
    lookup={tuple(sorted(f)):i for i,f in enumerate(faces)}
    if not len(lookup) or len(lookup)!=len(faces):
        raise ValueError("missing or duplicate interface")
    opposite=np.full(len(faces),-1,dtype=int)
    for cell in tet.tolist():
        for k,n in enumerate(cell):
            index=lookup.get(tuple(sorted(cell[:k]+cell[k+1:])))
            if index is not None:
                if opposite[index]>=0:
                    raise ValueError("internal pressure face")
                opposite[index]=n
    if np.any(opposite<0):
        raise ValueError("unattached pressure face")
    a,b,c=p[faces].transpose(1,0,2)
    area=.5*np.cross(b-a,c-a)
    side=np.einsum("ij,ij->i",area,p[opposite]-a)
    if np.any(side==0):
        raise ValueError("degenerate boundary")
    return -np.sign(side[:,None])*area


def assemble_blocks(dofs, blocks, n):
    shape=blocks.shape
    rows=np.broadcast_to(dofs[:,:,None],shape).ravel()
    cols=np.broadcast_to(dofs[:,None,:],shape).ravel()
    return sparse.coo_matrix((blocks.ravel(),(rows,cols)),shape=(n,n)).tocsc()


def material_frames(p,tet,vol,grad,inner,outer,axes):
    """Laplace depth, recovered outward normal and tangent frame per element.

    thickness is a local inverse-gradient estimate. It is not an independent
    image measurement. Reference volume weights avoid using node ID order.
    """
    if np.intersect1d(inner,outer).size:
        raise ValueError("zero-thickness wall")
    if not len(inner) or not len(outer):
        raise ValueError("inner and outer surfaces are required")
    depth=np.zeros(len(p))
    depth[outer]=1.
    free=np.ones(len(p),bool)
    free[inner]=free[outer]=False
    if free.any():
        lap=assemble_blocks(tet,(grad@grad.transpose(0,2,1))*vol[:,None,None],len(p))
        depth[free]=splu(lap[free][:,free]).solve(-(lap@depth)[free])
    raw=np.einsum("ea,eaj->ej",depth[tet],grad)
    grad_node=np.zeros_like(p)
    weights=np.zeros(len(p))
    for n in tet.T:
        np.add.at(grad_node,n,raw*vol[:,None])
        np.add.at(weights,n,vol)
    radial=(grad_node/weights[:,None])[tet].mean(axis=1)
    magnitude=np.linalg.norm(radial,axis=1)
    if not np.isfinite(magnitude).all() or np.any(magnitude<=1.e-12):
        raise ValueError("undefined transmural axis")
    radial/=magnitude[:,None]
    axes=np.asarray(axes,float)
    if axes.shape!=(len(tet),3) or not np.isfinite(axes).all():
        raise ValueError("a centerline direction is required at every wall cell")
    axial=axes-np.einsum("ij,ij->i",axes,radial)[:,None]*radial
    norms=np.linalg.norm(axial,axis=1)
    if np.any(norms<1.e-8):
        raise ValueError("centerline parallel to transmural axis")
    axial/=norms[:,None]
    return depth[tet].mean(axis=1),axial,np.cross(axial,radial),1./magnitude


def equilibrium(p,tet,vol,grad,load,clamped,young,poisson,*,rtol=1e-12,iterations=40,relaxation=.8):
    """Iterate S <- S + D B du on a frozen image geometry.

    Shear components are engineering strains, with stress stored as
    xx, yy, zz, xy, yz, zx. Constraint reactions are excluded from the
    free-DOF residual and carried separately for the force audit.
    """
    if not (0 < relaxation <= 1 and 0 < rtol < 1 and -1 < poisson < .5 and iterations>0):
        raise ValueError("invalid auxiliary elastic problem")
    young=np.broadcast_to(np.asarray(young,float),(len(tet),))
    if not np.isfinite(young).all() or np.any(young<=0):
        raise ValueError("invalid regional modulus")
    dofs=(3*tet[:,:,None]+np.arange(3)).reshape(-1,12)
    b=np.zeros((len(tet),6,12))
    for i in range(3):
        b[:,i,i::3]=grad[:,:,i]
    for k,(i,j) in enumerate(((0,1),(1,2),(2,0)),3):
        b[:,k,i::3]=grad[:,:,j]
        b[:,k,j::3]=grad[:,:,i]
    mu=young/(2*(1+poisson))
    lam=young*poisson/((1+poisson)*(1-2*poisson))
    d=np.zeros((len(tet),6,6))
    d[:,:3,:3]=lam[:,None,None]
    for k in range(3):
        d[:,k,k]+=2*mu
        d[:,k+3,k+3]=mu
    db=d@b
    bt=b.transpose(0,2,1)*vol[:,None,None]
    k=assemble_blocks(dofs,bt@db,p.size)
    free=np.ones(p.size,bool)
    free[np.asarray(clamped,int).ravel()]=False
    if not np.any(free) or np.count_nonzero(~free)<6:
        raise ValueError("wall requires both free and restrained components")
    solve=splu(k[free][:,free])
    force=np.asarray(load,float).reshape(-1)
    scale=np.linalg.norm(force[free])
    if not np.isfinite(force).all() or force.shape!=(p.size,):
        raise ValueError("invalid wall pressure loads")
    stress=np.zeros((len(tet),6))
    du=np.zeros(p.size)
    history=[]
    for i in range(iterations+1):
        local=np.einsum("eij,ej->ei",bt,stress)
        internal=np.bincount(dofs.ravel(),weights=local.ravel(),minlength=p.size)
        residual=force-internal
        norm=np.linalg.norm(residual[free])
        du[free]=solve.solve(residual[free])
        drift=np.linalg.norm(du.reshape(-1,3),axis=1).max()
        history.append(dict(iteration=i,residual_N=float(norm),relative=float(norm/scale) if scale else 0.,
                            correction_max_m=float(drift)))
        if norm<=scale*rtol:
            break
        if i==iterations:
            raise ValueError("initial stress iteration did not converge")
        stress+=relaxation*np.einsum("eij,ej->ei",db,du[dofs])
    if not np.isfinite(stress).all():
        raise ValueError("nonfinite initial stress")
    reaction=np.zeros_like(force)
    reaction[~free]=-residual[~free]
    return stress, dict(history=history,reference_load_N=float(scale),
        reaction_N=reaction.reshape(-1,3).sum(axis=0).tolist(),
        net_force_N=(reaction+force).reshape(-1,3).sum(axis=0).tolist())


def prepare(fluid_mesh,solid_mesh,path,*,inner_tag,outer_tag,fluid_tag,clamps,inside_pa,outside_pa,
            axes,regions,poisson,layers,phase,pressure_bounds_pa=None):
    """Write one portable wall reference and return a provenance receipt.

    Each layer is (upper_fraction, E_Pa, fiber_degrees_from_circumferential).
    Clamps map physical tags to fixed Cartesian components. Outer tissue
    springs are stress-free at the measured geometry. Pressure is a gauge.
    """
    if not (np.isfinite([inside_pa,outside_pa]).all() and isinstance(phase,str) and phase.strip()):
        raise ValueError("pressure datum and reference phase required")
    if pressure_bounds_pa is not None:
        lo,hi=pressure_bounds_pa
        if not np.isfinite([lo,hi]).all() or not lo<=inside_pa<=hi:
            raise ValueError("inconsistent reference pressure bounds")
    fp,ft,ff,fb=read_mesh(fluid_mesh)
    p,tet,faces,labels=read_mesh(solid_mesh)
    vol,grad=geometry(p,tet)
    inner=faces[labels==inner_tag]
    outer=faces[labels==outer_tag]
    fn={tuple(fp[n]):int(n) for n in np.unique(ff[fb==fluid_tag])}
    mapping=np.full(len(p),-1,dtype=int)
    for n in np.unique(inner):
        if tuple(p[n]) not in fn:
            raise ValueError("wall interface coordinates require exact matching")
        mapping[n]=fn.pop(tuple(p[n]))
    if fn or {tuple(sorted(r)) for r in mapping[inner]} != {tuple(sorted(r)) for r in ff[fb==fluid_tag]}:
        raise ValueError("nonconforming interface faces")
    other=mapping<0
    mapping[other]=len(fp)+np.arange(other.sum())
    lock=[]
    for tag,components in clamps.items():
        nodes=np.unique(faces[labels==tag])
        if not len(nodes) or not components or not set(components)<=set(range(3)):
            raise ValueError("invalid axial or end constraint")
        lock.extend((nodes[:,None]*3+list(components)).ravel())
    load=np.zeros_like(p)
    traction=-(inside_pa-outside_pa)*surface_area_vectors(p,tet,inner)
    for nodes in inner.T:
        np.add.at(load,nodes,traction/3)
    eta,z,t,h=material_frames(p,tet,vol,grad,np.unique(inner),np.unique(outer),axes)
    layers=np.asarray(layers,float)
    if (layers.ndim!=2 or layers.shape[1]!=3 or len(layers)==0 or not np.isfinite(layers).all()
            or layers[-1,0]!=1 or layers[0,0]<=0 or np.any(np.diff(layers[:,0])<=0)
            or np.any(layers[:,1]<=0) or np.any(abs(layers[:,2])>=90)):
        raise ValueError("invalid wall layer table")
    layer=np.searchsorted(layers[:,0],np.clip(eta,0,1))
    regions=np.asarray(regions)
    if regions.shape!=(len(tet),) or regions.dtype.kind not in "iu" or np.any((regions<0)|(regions>=4096)):
        raise ValueError("wall region IDs required")
    stress,audit=equilibrium(p,tet,vol,grad,load,lock,layers[layer,1],poisson)
    centers=p[tet].mean(axis=1)
    with Path(path).open("x",encoding="ascii",newline="\n") as stream:
        print("EON_WALL_REFERENCE_V1 SI",len(ft),len(tet),format(inside_pa,".17g"),format(outside_pa,".17g"),file=stream)
        for e,ids in enumerate(np.sort(mapping[tet]+1,axis=1)):
            values=(h[e],*layers[layer[e],1:],*z[e],*t[e],*stress[e],*centers[e])
            print(e+len(ft)+1,*ids,regions[e],layer[e],*(format(x,".17g") for x in values),file=stream)
    return dict(schema="eonmesh.wall-reference.v1",phase=phase,inside_pa=inside_pa,outside_pa=outside_pa,
        pressure_bounds_pa=pressure_bounds_pa,pressure_datum="uniform exterior, pressure in solver is transmural",
        poisson=poisson,clamps=clamps,outer_support="zero extension in reference state",layers=layers.tolist(),
        thickness_source="inverse magnitude of recovered Laplace depth gradient",
        thickness_range_m=[float(h.min()),float(h.max())],depth_range=[float(eta.min()),float(eta.max())],
        solid_sha256=digest(solid_mesh),fluid_sha256=digest(fluid_mesh),field_sha256=digest(path),**audit)
