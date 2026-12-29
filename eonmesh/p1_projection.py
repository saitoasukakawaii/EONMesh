"""MOPT-33: conservative continuous P1 L2 projection on nonnested Tet4 meshes.

Integrate the cross mass on the actual convex intersections, then solve
a constrained consistent-mass system. Material integrals and explicitly
prescribed target nodes are enforced simultaneously; no clipping or
renormalization of overlap weights. Geometry is static, in one coordinate
frame. This is not a divergence-free velocity projection or a restart.
"""
from array import array
from dataclasses import dataclass

import numpy as np

from .channel_transfer import evidence, paired_bundles
from .conservative_remap import _intersection_geometry, _tolerance, build_map
from .quality import analyze

_MASS=(np.ones((4,4))+np.eye(4))/20.


def _bary(vertices, tet):
    """Solve for all four right-hand sides of each integration piece."""
    basis=(tet[1:]-tet[0]).T
    rhs = (vertices - tet[0]).swapaxes(-1, -2)
    b = np.linalg.solve(basis, rhs).swapaxes(-1, -2)
    return np.concatenate((1 - b.sum(axis=-1, keepdims=True), b), axis=-1)


def cross_mass(left,right):
    """Physical 4x4 block: target basis rows, source basis columns."""
    g=_intersection_geometry(left,right,with_piece_weights=True)
    if g is None:
        return np.zeros((4,4),dtype=float)
    return _cross_from_geometry(g)


def _cross_from_geometry(g):
    """Integrate one stored intersection with the same piece order as P0."""
    a,b,vertices,faces,scale,volume,weights=g
    # A convex polyhedron is tiled by tetrahedra from an interior point
    # to the triangulated hull facets. Products of affine basis functions
    # integrate exactly on each subtetrahedron using the P1 mass identity.
    center=vertices.mean(axis=0)
    pieces = np.concatenate(
        (np.broadcast_to(center, (len(faces), 1, 3)), vertices[faces]), axis=1
    )
    if weights is None:
        weights = np.abs(np.linalg.det(pieces[:, 1:] - pieces[:, :1])) * scale**3 / 6
    active = weights > 0
    pieces = pieces[active]
    sa, ta = _bary(pieces, a), _bary(pieces, b)
    product = ta.sum(axis=1)[:, :, None] * sa.sum(axis=1)[:, None, :]
    moments = weights[active, None, None] / 20 * (product + ta.swapaxes(1, 2) @ sa)
    # Keep the original face-order accumulation for reproducible replay.
    block = np.zeros((4, 4))
    for moment in moments:
        block += moment
    total = weights.sum()
    if (not np.isfinite(block).all()
            or not np.isclose(total,volume,rtol=2e-10,atol=0)
            or not np.isclose(block.sum(),volume,rtol=2e-10,atol=0)
            or np.any(block < -2e-10*volume)):
        raise ValueError("invalid P1 intersection moment integration")
    return block


def _assemble_mass(cells,volumes,n):
    from scipy.sparse import coo_matrix

    row=np.broadcast_to(cells[:,:,None],(len(cells),4,4)).ravel()
    col=np.broadcast_to(cells[:,None,:],(len(cells),4,4)).ravel()
    return coo_matrix(((volumes[:,None,None]*_MASS).ravel(),(row,col)),
                      shape=(n,n)).tocsr()


def _constraints(cells,regions,volumes,n,labels):
    from scipy.sparse import coo_matrix

    measures=np.array([volumes[regions==tag].sum() for tag in labels])
    lookup=np.searchsorted(labels,regions)
    row=np.repeat(lookup,4)
    weight=np.repeat(volumes/(4*measures[lookup]),4)
    return coo_matrix((weight,(row,cells.ravel())),shape=(len(labels),n)).tocsr(),measures


@dataclass(frozen=True)
class ProjectionMap:
    source_cell: np.ndarray
    target_cell: np.ndarray
    blocks: np.ndarray
    source_coverage: np.ndarray
    target_coverage: np.ndarray
    tolerance: float
    candidate_pairs: int

    def validate(self, av,bv,r,s):
        i,j,C=self.source_cell,self.target_cell,self.blocks
        tol=_tolerance(self.tolerance)
        if (i.ndim!=1 or j.shape!=i.shape or not len(i)
                or i.dtype.kind not in "iu" or j.dtype.kind not in "iu"
                or i.min()<0 or i.max()>=len(av) or j.min()<0 or j.max()>=len(bv)
                or C.shape!=(len(i),4,4) or C.dtype.kind!="f" or not np.isfinite(C).all()
                or len(np.unique(np.column_stack((i,j)),axis=0))!=len(i)
                or type(self.candidate_pairs) is not int or self.candidate_pairs<len(i)):
            raise ValueError("invalid P1 overlap map")
        v=C.sum(axis=(1,2))
        if np.any(v<=0) or np.any(C < -2e-10*v[:,None,None]) or np.any(r[i]!=s[j]):
            raise ValueError("invalid or cross-material P1 intersection block")
        # Partition of unity, including the first moments of every source
        # and target basis function. Volume coverage alone is insufficient.
        src=np.zeros((len(av),4));dst=np.zeros((len(bv),4))
        np.add.at(src,i,C.sum(axis=1))
        np.add.at(dst,j,C.sum(axis=2))
        source_error=float(np.max(np.abs(4*src/av[:,None]-1)))
        target_error=float(np.max(np.abs(4*dst/bv[:,None]-1)))
        if (not np.isfinite(source_error+target_error) or max(source_error,target_error)>tol
                or not np.array_equal(src,self.source_coverage)
                or not np.array_equal(dst,self.target_coverage)):
            raise ValueError("P1 source or target first-moment coverage mismatch")
        return {"source_max_relative_first_moment_error":source_error,
                "target_max_relative_first_moment_error":target_error,
                "intersections":len(i),"candidate_pairs":self.candidate_pairs}


def build_projection(old_points,old_cells,old_regions,points,cells,regions,*,
                     tolerance=2e-9,max_pairs=1000000):
    result,_=_new_projection(old_points,old_cells,old_regions,points,cells,regions,
                             tolerance=tolerance,max_pairs=max_pairs)
    return result


def _new_projection(old_points,old_cells,old_regions,points,cells,regions,*,
                    tolerance,max_pairs):
    x,t,r,y,u,s=map(np.asarray,(old_points,old_cells,old_regions,points,cells,regions))
    # Store only sixteen doubles per overlap. Never retain a list of hulls.
    data = array("d")

    def collect(_i, _j, geometry):
        data.frombytes(_cross_from_geometry(geometry).tobytes())

    overlap=build_map(x,t,r,y,u,s,tolerance=tolerance,max_pairs=max_pairs,_on_overlap=collect)
    blocks=np.frombuffer(data,dtype=np.float64).reshape(-1,4,4)
    if len(blocks)!=len(overlap.volumes) or not np.allclose(
        blocks.sum(axis=(1,2)),overlap.volumes,rtol=2e-10,atol=0
    ):
        raise ValueError("P1 block volume differs from P0 overlap")
    src=np.zeros((len(t),4));dst=np.zeros((len(u),4))
    np.add.at(src,overlap.source,blocks.sum(axis=1))
    np.add.at(dst,overlap.target,blocks.sum(axis=2))
    result=ProjectionMap(overlap.source,overlap.target,blocks,src,dst,
                         overlap.tolerance,overlap.candidate_pairs)
    result.validate(overlap.source_volumes,overlap.target_volumes,r,s)
    for v in (blocks,src,dst):
        v.setflags(write=False)
    return result,overlap


def _inputs(old_points,old_cells,old_regions,points,cells,regions,values,
            fixed_nodes,fixed_values):
    x,t,r,y,u,s=map(np.asarray,(old_points,old_cells,old_regions,points,cells,regions))
    a,b=analyze(x,t,r),analyze(y,u,s)
    labels=np.unique(r)
    if not np.array_equal(labels,np.unique(s)) or len(labels)>32:
        raise ValueError("P1 projection requires identical material labels (at most 32)")
    v=np.asarray(values)
    if (v.ndim<1 or v.size==0 or v.shape[0]!=len(x)
            or v.dtype.kind not in "iuf" or not np.isfinite(v).all()):
        raise ValueError("expected finite source nodal P1 values")
    shape=(len(y),)+v.shape[1:]
    v=v.astype(float).reshape(len(x),-1)
    if fixed_nodes is None:
        if fixed_values is not None:
            raise ValueError("fixed values require explicit target node IDs")
        ids=np.empty(0,dtype=np.intp);g=np.empty((0,v.shape[1]))
    else:
        ids=np.asarray(fixed_nodes)
        g=np.asarray(fixed_values)
        if (ids.ndim!=1 or ids.dtype.kind not in "iu"
                or np.any(ids<0) or np.any(ids>=len(y))
                or len(np.unique(ids))!=len(ids)
                or g.shape!=(len(ids),)+shape[1:] or g.dtype.kind not in "iuf"
                or not np.isfinite(g).all()):
            raise ValueError("invalid prescribed target P1 nodes or values")
        ids=ids.astype(np.intp)
        g=g.astype(float).reshape(len(ids),v.shape[1])
    return x,t,r,y,u,s,a.volumes,b.volumes,labels,v,shape,ids,g


def _system(data,overlap):
    x,t,r,y,u,s,av,bv,labels,v,shape,ids,g=data
    info=overlap.validate(av,bv,r,s)
    # Divide the mass and RHS by the same total target volume. Constraint
    # rows are material averages, independent of the absolute length unit.
    measure=float(bv.sum())
    if not np.isfinite(measure) or measure<=0:
        raise ValueError("invalid total target measure")
    mass=_assemble_mass(u,bv/measure,len(y))
    rhs=np.zeros((len(y),v.shape[1]))
    for start in range(0,len(overlap.source_cell),8192):
        end=min(start+8192,len(overlap.source_cell))
        i,j=overlap.source_cell[start:end],overlap.target_cell[start:end]
        contribution=np.einsum("kab,kbc->kac",overlap.blocks[start:end]/measure,v[t[i]])
        np.add.at(rhs,u[j],contribution)
    source_constraint,source_measure=_constraints(t,r,av,len(x),labels)
    target_constraint,target_measure=_constraints(u,s,bv,len(y),labels)
    # Source integral / target material measure, not merely source average.
    required=(source_constraint@v)*(source_measure/target_measure)[:,None]
    if not np.isfinite(rhs).all() or not np.isfinite(required).all():
        raise ValueError("nonfinite P1 projection system")
    free=np.setdiff1d(np.arange(len(y),dtype=np.intp),ids,assume_unique=False)
    return mass,rhs,target_constraint,required,free,info


def _audit_solution(data,system,result,multipliers,tolerance):
    x,t,r,y,u,s,av,bv,labels,v,shape,ids,g=data
    mass,rhs,B,required,free,info=system
    p=np.asarray(result,dtype=float).reshape(len(y),-1)
    lam=np.asarray(multipliers,dtype=float)
    if (p.shape!=(len(y),v.shape[1]) or lam.shape!=(len(labels),v.shape[1])
            or not np.isfinite(p).all() or not np.isfinite(lam).all()
            or not np.array_equal(p[ids],g)):
        raise ValueError("invalid P1 result or prescribed node mismatch")
    residual=mass@p-rhs+B.T@lam
    scale=np.maximum(np.max(np.abs(v),axis=0),np.max(np.abs(p),axis=0))
    # The normalized mass and constraint rows have dimensionless magnitude.
    residual_scale=np.max(np.abs(mass@p)+np.abs(rhs)+np.abs(B.T@lam),axis=0)
    error=np.max(np.abs(residual[free]),axis=0) if len(free) else np.zeros(v.shape[1])
    if not np.isfinite(error).all() or np.any(error>5e-10*residual_scale+1e-13*scale):
        raise ValueError("P1 free-row stationarity residual failed")
    regions={}
    for k,tag in enumerate(labels):
        sm,tm=r==tag,s==tag
        before=(v[t[sm]].mean(axis=1)*av[sm,None]).sum(axis=0)
        after=(p[u[tm]].mean(axis=1)*bv[tm,None]).sum(axis=0)
        absolute_scale=(np.abs(v[t[sm]]).mean(axis=1)*av[sm,None]).sum(axis=0)
        absolute=np.abs(before-after)
        if (not np.isfinite(absolute).all() or not np.isfinite(absolute_scale).all()
                or np.any(absolute>(tolerance+1e-12)*absolute_scale)):
            raise ValueError("P1 material integral conservation failed")
        regions[str(int(tag))]=float(np.max(np.divide(absolute,absolute_scale,
            out=np.zeros_like(absolute),where=absolute_scale>0)))
    # Also require average constraints explicitly; this detects an infeasible
    # fully prescribed zero source even when the free block is empty.
    if np.any(np.abs(B@p-required)>(tolerance+1e-12)*scale):
        raise ValueError("P1 material average constraint failed")
    return dict(info,regional_integral_relative_error=regions,
                max_free_row_residual=float(error.max()),
                fixed_nodes=len(ids),free_nodes=len(free))


def project(old_points,old_cells,old_regions,points,cells,regions,values,*,
            fixed_nodes=None,fixed_values=None,overlap=None,tolerance=2e-9,max_pairs=1000000,
            return_cell_map=False):
    """Return projected continuous nodal field, multipliers and diagnostics.

    Fixed node indices are zero-based in target point order; all components
    at those nodes are prescribed exactly. Regional integrals are equality
    constraints, not penalty terms. Singular/dependent constraints are
    solved on their range and must still pass all independent checks. A new
    projection can also return its P0 intersection map for cell histories.
    """
    tol=_tolerance(tolerance)
    data=_inputs(old_points,old_cells,old_regions,points,cells,regions,values,
                 fixed_nodes,fixed_values)
    if overlap is None:
        overlap,cell_map=_new_projection(*data[:6],tolerance=tol,max_pairs=max_pairs)
    else:
        if return_cell_map:
            raise ValueError("a supplied P1 projection has no original P0 map")
        _verify_blocks(data,overlap)
    solution = _solve_projection(data, overlap, tol)
    return (*solution, cell_map) if return_cell_map else solution


def _solve_projection(data, overlap, tol):
    """Use a map constructed here or verified against the supplied meshes."""
    from scipy.sparse.linalg import splu

    _,_,_,y,_,_,_,_,labels,v,shape,ids,g=data
    if overlap.tolerance!=tol:
        raise ValueError("P1 overlap tolerance differs from projection")
    system=_system(data,overlap)
    mass,rhs,B,required,free,info=system
    result=np.zeros((len(y),v.shape[1]));result[ids]=g
    lam=np.zeros((len(labels),v.shape[1]))
    if len(free):
        A=mass[free][:,free].tocsc()
        D=B[:,free].tocsr()
        lifting=mass[free][:,ids]@g
        b=rhs[free]-lifting
        h=required-B[:,ids]@g
        try:
            factor=splu(A)
            z=factor.solve(b)
            W=factor.solve(D.T.toarray())
        except RuntimeError as exc:
            raise ValueError("P1 free mass factorization failed") from exc
        S=D@W
        S=.5*(S+S.T)
        eigen,Q=np.linalg.eigh(S)
        limit=max(0.,float(eigen[-1]))*1e-12
        if np.any(eigen < -max(limit,1e-15)):
            raise ValueError("P1 constraint Schur complement is not positive semidefinite")
        active=eigen>max(limit,0.)
        if active.any():
            lam=Q[:,active]@((Q[:,active].T@(D@z-h))/eigen[active,None])
        result[free]=z-W@lam
    info=_audit_solution(data,system,result,lam,tol)
    return result.reshape(shape),lam,info


def _verify_blocks(data,overlap):
    """Recompute each positive block against actual geometry."""
    x,t,r,y,u,s,av,bv,*_=data
    overlap.validate(av,bv,r,s)
    for i,j,C in zip(overlap.source_cell,overlap.target_cell,overlap.blocks):
        exact=cross_mass(x[t[i]],y[u[j]])
        if not np.allclose(exact,C,rtol=1e-10,atol=1e-13*float(C.sum())):
            raise ValueError("P1 saved cross-mass block differs from intersection geometry")


def _load_fixed(path):
    if path is None:
        return None,None
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!={"nodes","values"}:
            raise ValueError("fixed NPZ requires nodes and values")
        return f["nodes"],f["values"]


def _bundle_inputs(source,target,field,fixed):
    from pathlib import Path

    from .bundle import _hash
    from .partition import _load

    if Path(field).suffix.lower()!=".npy" or (fixed is not None and Path(fixed).suffix.lower()!=".npz"):
        raise ValueError("P1 inputs require a nodal NPY field and optional fixed NPZ")
    paths=[source/"manifest.json",target/"manifest.json",field]
    if fixed is not None:
        paths.append(fixed)
    identity={"source_manifest_sha256":_hash(paths[0]),"target_manifest_sha256":_hash(paths[1]),
              "source_field_sha256":_hash(paths[2]),"fixed_sha256":_hash(paths[3]) if fixed else None}
    old,new=_load(source),_load(target)
    if old[5] is not None or new[5] is not None:
        raise ValueError("anatomical sublabels require an anatomy-aware P1 projection")
    old,new,meta=paired_bundles(source,target,old,new)
    identity.update(meta)
    values=np.load(field,allow_pickle=False)
    ids,g=_load_fixed(fixed)
    return identity,old,new,values,ids,g


def export(source,target,field,destination,*,fixed=None,tolerance=2e-9,max_pairs=1000000):
    """Build immutable P1 evidence with actual cross moments and multipliers."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .bundle import _hash, _write_json

    source,target,field=map(lambda p:Path(p).resolve(strict=True),(source,target,field))
    fixed=Path(fixed).resolve(strict=True) if fixed is not None else None
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest=dest.resolve()
    if any(dest==p or p in dest.parents for p in (source,target)):
        raise ValueError("projection output must be outside input bundles")
    identity,old,new,values,ids,g=_bundle_inputs(source,target,field,fixed)
    data=_inputs(*old[:3],*new[:3],values,ids,g)
    overlap=build_projection(*data[:6],tolerance=tolerance,max_pairs=max_pairs)
    result,lam,info=_solve_projection(data,overlap,_tolerance(tolerance))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".p1-projection-") as tmp:
        stage=Path(tmp)/"publish";stage.mkdir()
        np.savez_compressed(stage/"cross_mass.npz",source_cell=overlap.source_cell,
            target_cell=overlap.target_cell,blocks=overlap.blocks,
            source_coverage=overlap.source_coverage,target_coverage=overlap.target_coverage,
            multipliers=lam,**evidence(data[8],identity.get("fluid_components"),
                                      "material_labels","component_labels"))
        np.save(stage/"field.npy",result,allow_pickle=False)
        report={"format":1,"method":"tetrahedral-overlap-constrained-P1",
                **identity,"source_nodes":len(old[0]),"target_nodes":len(new[0]),
                "field_shape":list(result.shape),"coverage_tolerance":overlap.tolerance,
                "max_pairs":max_pairs,"sha256":{p.name:_hash(p) for p in stage.iterdir()},
                "scope":"continuous nodal L2 projection, not divergence-free or native restart",
                **info}
        _write_json(stage/"projection.json",report)
        verify(source,target,field,stage,fixed=fixed)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return report


def verify(source,target,field,directory,*,fixed=None):
    """Audit stored geometry and KKT residual without re-solving or searching."""
    from pathlib import Path

    from .bundle import _consistent, _hash
    from .config import load_json

    source,target,field,directory=map(Path,(source,target,field,directory))
    fixed=Path(fixed) if fixed is not None else None
    report=load_json(directory/"projection.json")
    if report.get("format")!=1 or report.get("method")!="tetrahedral-overlap-constrained-P1":
        raise ValueError("invalid P1 projection receipt")
    identity,old,new,values,ids,g=_bundle_inputs(source,target,field,fixed)
    if any(report.get(k)!=v for k,v in identity.items()):
        raise ValueError("P1 projection input identity mismatch")
    if report.get("sha256")!={name:_hash(directory/name) for name in ("field.npy","cross_mass.npz")}:
        raise ValueError("P1 projection output hash mismatch")
    data=_inputs(*old[:3],*new[:3],values,ids,g)
    count,limit=report["candidate_pairs"],report["max_pairs"]
    if type(count) is not int or type(limit) is not int or not 1<=count<=limit<=100000000:
        raise ValueError("invalid P1 pair budget receipt")
    with np.load(directory/"cross_mass.npz",allow_pickle=False) as f:
        keys=("source_cell","target_cell","blocks","source_coverage","target_coverage")
        expected=evidence(data[8],identity.get("fluid_components"),
                          "material_labels","component_labels")
        if len(f.files)!=len(set(f.files)) or set(f.files)!=set(keys)|{"multipliers"}|set(expected):
            raise ValueError("invalid P1 cross-mass evidence archive")
        overlap=ProjectionMap(*(f[k] for k in keys),_tolerance(report["coverage_tolerance"]),count)
        lam=f["multipliers"]
        if any(not np.array_equal(f[k],v) for k,v in expected.items()):
            raise ValueError("P1 material labels mismatch")
    _verify_blocks(data,overlap)
    system=_system(data,overlap)
    field_result=np.load(directory/"field.npy",allow_pickle=False)
    if field_result.shape!=data[10] or field_result.dtype.kind!="f":
        raise ValueError("P1 saved target field shape/type mismatch")
    info=_audit_solution(data,system,field_result,lam,overlap.tolerance)
    if (report.get("source_nodes")!=len(old[0]) or report.get("target_nodes")!=len(new[0])
            or report.get("field_shape")!=list(field_result.shape)
            or not _consistent({k:report[k] for k in info},info)):
        raise ValueError("P1 diagnostic receipt mismatch")
    # Rebind inputs after the expensive independent geometry check.
    end,*_=_bundle_inputs(source,target,field,fixed)
    if end!=identity:
        raise ValueError("P1 projection inputs changed during audit")
    return report


def main():
    import argparse
    import json
    from pathlib import Path

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("target",type=Path)
    parser.add_argument("field",type=Path)
    parser.add_argument("--fixed",type=Path)
    parser.add_argument("-o","--out",type=Path,required=True)
    parser.add_argument("--tolerance",type=float,default=2e-9)
    parser.add_argument("--max-pairs",type=int,default=1000000)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    report=(verify(args.source,args.target,args.field,args.out,fixed=args.fixed) if args.check else
            export(args.source,args.target,args.field,args.out,fixed=args.fixed,
                   tolerance=args.tolerance,max_pairs=args.max_pairs))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
