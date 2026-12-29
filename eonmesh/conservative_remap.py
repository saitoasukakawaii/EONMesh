"""MOPT-33: material-preserving nonnested P0 remap by tetrahedron intersection.

The meshes must be valid, nonoverlapping conforming partitions of the same
material domains. Coverage is checked on both sides without renormalization.
This is floating-point polyhedral intersection, not an exact-predicate
collision certificate or an arbitrary FSI restart mapper.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .quality import analyze

_TRIPLES = np.asarray(list(combinations(range(8), 3)), dtype=np.intp)
_INSIDE = 2e-12
_DEDUP = 4e-12
# Heuristic resolution screen, not a certified floating-point error bound.
# Compare a 64-ulp normalized roundoff scale with the default per-cell
# relative coverage tolerance. It is not a relaxation of that tolerance.
_FAST_MIN_SINGULAR = 64*np.finfo(float).eps/2e-9


def _planes(t):
    basis = (t[1:]-t[0]).T
    if np.linalg.cond(basis)>1e8:
        raise ValueError("intersection tetrahedron is too ill-conditioned")
    inv = np.linalg.inv(basis)
    # lambda_0 >= 0 and lambda_i >= 0 in the same local frame.
    a = np.vstack((inv.sum(axis=0), -inv))
    b = a@t[0]
    b[0] += 1.
    lengths = np.linalg.norm(a,axis=1)
    return a/lengths[:,None], b/lengths


def _intersection_geometry(left, right, *, with_piece_weights=False):
    """Normalized convex overlap geometry and physical volume, or None.

    The usual six-element private result is preserved. Consumers that
    integrate pieces may request a seventh entry containing rational
    fallback piece volumes (None for the original fast path).
    """
    from scipy.spatial import ConvexHull, QhullError

    x,y = (np.asarray(v,dtype=float) for v in (left,right))
    if any(v.shape!=(4,3) or not np.isfinite(v).all() for v in (x,y)):
        raise ValueError("expected finite tetrahedra of shape (4,3)")
    if np.any(np.minimum(x.max(axis=0),y.max(axis=0))
              <=np.maximum(x.min(axis=0),y.min(axis=0))):
        return None
    lo=np.minimum(x.min(axis=0),y.min(axis=0))
    hi=np.maximum(x.max(axis=0),y.max(axis=0))
    scale=float((hi-lo).max())
    if not np.isfinite(scale) or scale<=0:
        raise ValueError("invalid intersection scale")
    a=(x-lo)/scale
    b=(y-lo)/scale
    def rational():
        # Use the original binary64 coordinates, not rounded candidates.
        from .exact_overlap import intersection
        exact=intersection(x,y,lo,scale)
        if exact is None:
            return None
        vertices,faces,weights,volume=exact
        if not np.isclose(weights.sum(),volume,rtol=2e-10,atol=0):
            raise ValueError("exact intersection piece volume differs")
        result=(a,b,vertices,faces,scale,volume)
        return (*result,weights) if with_piece_weights else result

    pa,qa=_planes(a)
    pb,qb=_planes(b)
    planes=np.vstack((pa,pb))
    rhs=np.r_[qa,qb]
    # The vertices of an intersection of convex polyhedra are the feasible
    # intersections of three independent supporting planes. Include original
    # vertices explicitly for coincident faces and fully contained cells.
    mat=planes[_TRIPLES]
    good=np.abs(np.linalg.det(mat))>1e-13
    candidates=np.vstack((a,b,np.linalg.solve(mat[good],
                           rhs[_TRIPLES[good]][...,None])[...,0]))
    inside=candidates[np.all(candidates@planes.T<=rhs+_INSIDE,axis=1)]
    unique=[]
    for point in inside:
        if not any(np.max(np.abs(point-v))<=_DEDUP for v in unique):
            unique.append(point)
    # Deduplication can collapse a genuine but tiny 3D intersection.
    # Only the original binary64 halfspaces can settle this ambiguity.
    if len(unique)<4:
        return rational()
    vertices=np.asarray(unique)
    singular=np.linalg.svd(vertices-vertices[0],compute_uv=False)
    # A positive numerical rank and a self-consistent Qhull subdivision
    # do not establish that a thin candidate hull has resolved volume.
    # Recheck against original coordinates before trusting such hulls.
    if singular[-1]<=_FAST_MIN_SINGULAR*max(1.,singular[0]):
        return rational()
    try:
        hull=ConvexHull(vertices)
    except QhullError:
        return rational()
    volume=float(hull.volume*scale**3)
    if not np.isfinite(volume) or volume<=0:
        return rational()
    # Qhull can return normally on an almost coplanar candidate while its
    # hull measure disagrees with the explicit tetrahedral subdivision.
    # Detect that inconsistency at the shared geometry layer, before P0
    # and P1 consumers could select different volume measures.
    center=vertices.mean(axis=0)
    pieces=np.concatenate((np.broadcast_to(center,(len(hull.simplices),1,3)),
                           vertices[hull.simplices]),axis=1)
    weights=np.abs(np.linalg.det(pieces[:,1:]-pieces[:,:1]))*scale**3/6
    # Keep the existing 2e-10 subdivision gate; retry, never relax it.
    if (not np.isfinite(weights).all()
            or not np.isclose(weights.sum(),volume,rtol=2e-10,atol=0)):
        return rational()
    result=(a,b,vertices,hull.simplices,scale,volume)
    return (*result,None) if with_piece_weights else result


def intersection_volume(left, right):
    """Volume of two positive tetrahedra (zero for disjoint/touching cells)."""
    overlap=_intersection_geometry(left,right)
    return 0. if overlap is None else overlap[-1]


def intersection_subtetrahedra(left,right):
    """Positive-volume common-refinement pieces in pair-normalized coordinates.

    Reuse the MOPT-33 geometry and hull; return pieces, physical volumes,
    origin and scale for the independent reference projection.
    """
    g=_intersection_geometry(left,right,with_piece_weights=True)
    if g is None:
        return np.empty((0,4,3)),np.empty(0),None,None
    origin=np.minimum(np.asarray(left,dtype=float).min(axis=0),
                      np.asarray(right,dtype=float).min(axis=0))
    pieces,volumes=_subtetrahedra(g)
    return pieces,volumes,origin,g[4]


def _subtetrahedra(g):
    """Positive normalized pieces and physical weights for one accepted pair."""
    _,_,vertices,faces,scale,volume,weights=g
    center=vertices.mean(axis=0)
    pieces=np.concatenate((np.broadcast_to(center,(len(faces),1,3)),vertices[faces]),axis=1)
    # Exact fallback weights avoid catastrophic determinant cancellation
    # in thin pieces after normalized coordinates are rounded to float.
    volumes=(np.abs(np.linalg.det(pieces[:,1:]-pieces[:,:1]))/6*scale**3
             if weights is None else weights)
    if not np.isfinite(volumes).all() or not np.isclose(volumes.sum(),volume,rtol=2e-10,atol=0):
        raise ValueError("intersection hull subdivision volume differs")
    good=volumes>0
    return pieces[good],volumes[good]


class _AabbTree:
    """Deterministic median-split AABB tree; no global all-pairs matrix."""
    def __init__(self, lo, hi, ids):
        self.lo=lo[ids].min(axis=0)
        self.hi=hi[ids].max(axis=0)
        self.ids=None
        self.children=()
        if len(ids)<=16:
            self.ids=ids
            return
        centers=lo[ids]+.5*(hi[ids]-lo[ids])
        axis=int(np.argmax(np.ptp(centers,axis=0)))
        order=ids[np.lexsort((ids,centers[:,axis]))]
        cut=len(ids)//2
        self.children=(_AabbTree(lo,hi,order[:cut]),_AabbTree(lo,hi,order[cut:]))

    def query(self, lo, hi, source_lo, source_hi):
        if np.any(np.minimum(hi,self.hi)<=np.maximum(lo,self.lo)):
            return
        if self.ids is not None:
            ids=self.ids
            mask=np.all(np.minimum(source_hi[ids],hi)>np.maximum(source_lo[ids],lo),axis=1)
            yield from ids[mask]
        else:
            for child in self.children:
                yield from child.query(lo,hi,source_lo,source_hi)


def _coverage(i,j,w,av,bv,tolerance):
    if (i.ndim!=1 or j.shape!=i.shape or w.shape!=i.shape or not len(i)
            or i.dtype.kind not in "iu" or j.dtype.kind not in "iu"
            or i.min()<0 or i.max()>=len(av) or j.min()<0 or j.max()>=len(bv)
            or w.dtype.kind!="f" or not np.isfinite(w).all() or np.any(w<=0)):
        raise ValueError("invalid conservative overlap records")
    if len(np.unique(np.column_stack((i,j)),axis=0))!=len(i):
        raise ValueError("duplicate conservative overlap record")
    a=np.bincount(i.astype(np.intp),weights=w,minlength=len(av))
    b=np.bincount(j.astype(np.intp),weights=w,minlength=len(bv))
    da=float(np.max(np.abs(a/av-1)))
    db=float(np.max(np.abs(b/bv-1)))
    if not np.isfinite(da+db) or max(da,db)>tolerance:
        raise ValueError(f"nonmatching material volume coverage: source={da:.6g}, target={db:.6g}")
    return da,db


def _tolerance(value):
    if type(value) not in (int,float) or not np.isfinite(value) or not 0<value<=1e-8:
        raise ValueError("coverage tolerance must be in (0,1e-8]")
    return float(value)


@dataclass(frozen=True)
class OverlapMap:
    source: np.ndarray
    target: np.ndarray
    volumes: np.ndarray
    source_volumes: np.ndarray
    target_volumes: np.ndarray
    source_regions: np.ndarray
    target_regions: np.ndarray
    tolerance: float
    candidate_pairs: int

    def validate(self):
        tol=_tolerance(self.tolerance)
        av,bv=self.source_volumes,self.target_volumes
        for a,r in ((av,self.source_regions),(bv,self.target_regions)):
            if (a.ndim!=1 or not len(a) or not np.isfinite(a).all() or np.any(a<=0)
                    or r.shape!=a.shape or r.dtype.kind not in "iu" or np.any(r<=0)):
                raise ValueError("invalid overlap source or target cell measures")
        da,db=_coverage(self.source,self.target,self.volumes,av,bv,tol)
        if np.any(self.source_regions[self.source]!=self.target_regions[self.target]):
            raise ValueError("overlap crosses a material boundary")
        return {"source_max_relative_coverage_error":da,
                "target_max_relative_coverage_error":db,
                "intersections":len(self.volumes),"candidate_pairs":self.candidate_pairs}

    def apply(self, values, *, backend="python"):
        """Volume-weighted target P0 averages, with regional signed conservation."""
        report=self.validate()
        a=np.asarray(values)
        if (a.ndim<1 or a.size==0 or a.shape[0]!=len(self.source_volumes)
                or a.dtype.kind not in "iuf" or not np.isfinite(a).all()):
            raise ValueError("expected one finite source cell-average field")
        a=a.astype(float)
        tail=(1,)*(a.ndim-1)
        if backend == "native":
            from .native import _remap
            b = _remap(self.source, self.target, self.volumes, self.source_volumes,
                       self.target_volumes, self.source_regions, self.target_regions,
                       a, self.tolerance)
        elif backend == "python":
            b=np.zeros((len(self.target_volumes),)+a.shape[1:],dtype=float)
            np.add.at(b,self.target,a[self.source]*self.volumes.reshape((-1,)+tail))
            b/=self.target_volumes.reshape((-1,)+tail)
        else:
            raise ValueError("unknown transfer backend")
        if not np.isfinite(b).all():
            raise ValueError("nonfinite target cell averages")
        errors={}
        for r in np.unique(self.source_regions):
            sm,tm=self.source_regions==r,self.target_regions==r
            source=a[sm]*self.source_volumes[sm].reshape((-1,)+tail)
            target=b[tm]*self.target_volumes[tm].reshape((-1,)+tail)
            before,after=source.sum(axis=0),target.sum(axis=0)
            scale=np.abs(source).sum(axis=0)
            absolute=np.abs(after-before)
            if not np.isfinite(absolute).all() or not np.isfinite(scale).all():
                raise ValueError("nonfinite material integral")
            if np.any(absolute>(self.tolerance+1e-12)*scale):
                raise ValueError("nonmatching remap failed material conservation")
            relative=np.divide(absolute,scale,out=np.zeros_like(absolute),where=scale>0)
            errors[str(int(r))]=float(np.max(relative))
        return b,dict(report,regional_integral_relative_error=errors)


def build_map(old_points, old_cells, old_regions, points, cells, regions, *,
              tolerance=2e-9, max_pairs=1000000, backend="python",
              _on_overlap=None, _max_intersections=None):
    """Construct a bounded-work overlap map for nonnested Tet4 meshes.

    The internal Python consumer receives the source and target indices
    and each accepted common refinement in map order. Accumulators are
    private to the caller until the full coverage test passes.
    """
    tolerance=_tolerance(tolerance)
    if type(max_pairs) is not int or not 1<=max_pairs<=100000000:
        raise ValueError("max_pairs must be an integer in [1,100000000]")
    if _on_overlap is not None and (backend != "python" or not callable(_on_overlap)):
        raise ValueError("overlap geometry requires a Python consumer")
    if _max_intersections is not None and (
        type(_max_intersections) is not int or _max_intersections < 1
    ):
        raise ValueError("invalid reference projection intersection budget")
    if backend == "native":
        from .native import core
        intersect = core().intersection_volume
    elif backend == "python":
        intersect = intersection_volume
        # Explicit dependency failure even if no pair is found.
        try:
            from scipy.spatial import ConvexHull  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("nonnested remap requires eonmesh[dissection] (SciPy)") from exc
    else:
        raise ValueError("unknown overlap backend")
    x,t,r,y,u,s=map(np.asarray,(old_points,old_cells,old_regions,points,cells,regions))
    a,b=analyze(x,t,r),analyze(y,u,s)
    if set(r)!=set(s):
        raise ValueError("source and target material labels differ")
    old=x[t].astype(float)
    new=y[u].astype(float)
    lo,hi=old.min(axis=1),old.max(axis=1)
    tree=_AabbTree(lo,hi,np.arange(len(t),dtype=np.intp))
    separated = None
    if backend == "python":
        from .exact_overlap import face_separator

        separated = face_separator(old, new, a.volumes, b.volumes)
    src,dst,volumes=[],[],[]
    count=0
    for j,v in enumerate(new):
        for i in tree.query(v.min(axis=0),v.max(axis=0),lo,hi):
            count+=1
            if count>max_pairs:
                raise ValueError("intersection candidate-pair budget exceeded")
            if separated is not None and separated(i, j):
                continue
            if _on_overlap is None:
                value=intersect(old[i],v)
            else:
                geometry = _intersection_geometry(old[i], v, with_piece_weights=True)
                if geometry is None:
                    continue
                value = geometry[5]
            if value==0:
                continue
            if value>min(a.volumes[i],b.volumes[j])*(1+tolerance):
                raise ValueError("intersection exceeds a cell volume")
            if r[i]!=s[j]:
                # Numerical debris below a small fraction of the coverage
                # tolerance is not transferred across a material interface.
                if value>0.1*tolerance*min(a.volumes[i],b.volumes[j]):
                    raise ValueError("nonmatching remap crosses a material interface")
                continue
            if _max_intersections is not None and len(volumes) >= _max_intersections:
                raise ValueError("reference projection intersection budget exceeded")
            if _on_overlap is not None:
                _on_overlap(int(i), j, geometry)
            src.append(int(i));dst.append(j);volumes.append(value)
    overlap=OverlapMap(np.asarray(src,dtype=np.intp),np.asarray(dst,dtype=np.intp),
        np.asarray(volumes,dtype=float),a.volumes,b.volumes,r.copy(),s.copy(),tolerance,count)
    overlap.validate()
    for v in (overlap.source,overlap.target,overlap.volumes,overlap.source_volumes,
              overlap.target_volumes,overlap.source_regions,overlap.target_regions):
        v.setflags(write=False)
    return overlap


def export(source, target, field, destination, *, tolerance=2e-9, max_pairs=1000000):
    """Publish a source-bound P0 field and overlap map on verified Tet4 bundles."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .bundle import _hash, _write_json
    from .partition import _load

    source,target,field=map(lambda p:Path(p).resolve(strict=True),(source,target,field))
    raw=Path(destination).absolute()
    if raw.exists() or raw.is_symlink():
        raise FileExistsError(raw)
    dest=raw.resolve()
    if any(p==dest or p in dest.parents for p in (source,target)):
        raise ValueError("remap destination must be outside input bundles")
    if field.suffix.lower()!=".npy" or not field.is_file():
        raise ValueError("source field must be a cell-ordered .npy array")
    manifests=(source/"manifest.json",target/"manifest.json")
    identity=tuple(_hash(p) for p in (*manifests,field))
    old=_load(source);new=_load(target)
    if old[5] is not None or new[5] is not None:
        raise ValueError("anatomically labelled meshes require an anatomy-aware remap")
    from .channel_transfer import evidence, paired_bundles

    old,new,meta=paired_bundles(source,target,old,new)
    values=np.load(field,allow_pickle=False)
    overlap=build_map(*old[:3],*new[:3],tolerance=tolerance,max_pairs=max_pairs)
    result,diagnostics=overlap.apply(values)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".conservative-remap-") as tmp:
        stage=Path(tmp)/"publish";stage.mkdir()
        np.savez_compressed(stage/"overlap.npz",source_cell=overlap.source,
            target_cell=overlap.target,overlap_m3=overlap.volumes,
            source_volume_m3=overlap.source_volumes,target_volume_m3=overlap.target_volumes,
            **evidence(old[2],meta,"source_region","source_component"),
            **evidence(new[2],meta,"target_region","target_component"))
        np.save(stage/"field.npy",result,allow_pickle=False)
        # A second source verification prevents publication from stale inputs.
        from .bundle import check
        check(source);check(target)
        if tuple(_hash(p) for p in (*manifests,field))!=identity:
            raise ValueError("remap source, target or field changed during transfer")
        report={"format":1,"method":"tetrahedral-overlap-P0",**meta,
                "source_manifest_sha256":identity[0],"target_manifest_sha256":identity[1],
                "source_field_sha256":identity[2],"source_cells":len(old[1]),
                "target_cells":len(new[1]),"field_shape":list(result.shape),
                "coverage_tolerance":overlap.tolerance,"max_pairs":max_pairs,
                "sha256":{p.name:_hash(p) for p in stage.iterdir()},
                "scope":"cell averages; not a native restart or P1 momentum projection",
                **diagnostics}
        _write_json(stage/"remap.json",report)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return report


def verify(source,target,field,directory):
    """Recheck saved intersections and P0 values without rerunning the search."""
    from pathlib import Path

    from .bundle import _consistent, _hash
    from .config import load_json
    from .partition import _load

    source,target,field,directory=map(Path,(source,target,field,directory))
    report=load_json(directory/"remap.json")
    if report.get("format")!=1 or report.get("method")!="tetrahedral-overlap-P0":
        raise ValueError("invalid remap receipt")
    identity=tuple(_hash(p) for p in (source/"manifest.json",target/"manifest.json",field))
    if identity!=(report.get("source_manifest_sha256"),report.get("target_manifest_sha256"),
                  report.get("source_field_sha256")):
        raise ValueError("remap input identity mismatch")
    hashes={name:_hash(directory/name) for name in ("field.npy","overlap.npz")}
    if report.get("sha256")!=hashes:
        raise ValueError("remap output hash mismatch")
    old,new=_load(source),_load(target)
    if old[5] is not None or new[5] is not None:
        raise ValueError("anatomically labelled meshes require an anatomy-aware remap")
    from .channel_transfer import evidence, paired_bundles

    old,new,meta=paired_bundles(source,target,old,new)
    if any(report.get(k)!=v for k,v in meta.items()):
        raise ValueError("invalid transfer channel declaration")
    expected={**evidence(old[2],meta,"source_region","source_component"),
              **evidence(new[2],meta,"target_region","target_component")}
    with np.load(directory/"overlap.npz",allow_pickle=False) as data:
        keys=("source_cell","target_cell","overlap_m3","source_volume_m3","target_volume_m3")
        if len(data.files)!=len(set(data.files)) or set(data.files)!=set(keys)|set(expected):
            raise ValueError("invalid overlap archive")
        arrays=[data[k] for k in keys]+[old[2],new[2]]
        if (not np.array_equal(arrays[3],old[3].volumes)
                or not np.array_equal(arrays[4],new[3].volumes)
                or any(not np.array_equal(data[k],v) for k,v in expected.items())):
            raise ValueError("saved cell identities or volumes differ from source geometry")
    count,limit=report["candidate_pairs"],report["max_pairs"]
    if type(count) is not int or type(limit) is not int or not len(arrays[0])<=count<=limit<=100000000:
        raise ValueError("invalid remap candidate-pair receipt")
    overlap=OverlapMap(*arrays,_tolerance(report["coverage_tolerance"]),count)
    overlap.validate()
    # Recompute every recorded positive overlap from the actual source and
    # target tetrahedra. Two-sided coverage ensures omitted significant
    # intersections cannot be concealed by missing entries for valid meshes.
    for i,j,w in zip(overlap.source,overlap.target,overlap.volumes):
        actual=intersection_volume(old[0][old[1][i]],new[0][new[1][j]])
        if not np.isclose(actual,w,rtol=1e-10,atol=0):
            raise ValueError("saved intersection differs from geometry")
    expected,diagnostics=overlap.apply(np.load(field,allow_pickle=False))
    actual=np.load(directory/"field.npy",allow_pickle=False)
    if not np.array_equal(actual,expected):
        raise ValueError("saved target field differs from overlap transfer")
    if (report.get("source_cells")!=len(old[1]) or report.get("target_cells")!=len(new[1])
            or report.get("field_shape")!=list(expected.shape)
            or not _consistent({k:report[k] for k in diagnostics},diagnostics)):
        raise ValueError("remap diagnostic receipt mismatch")
    if tuple(_hash(p) for p in (source/"manifest.json",target/"manifest.json",field))!=identity:
        raise ValueError("remap inputs changed during audit")
    return report


def main():
    import argparse
    import json
    from pathlib import Path

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("target",type=Path)
    parser.add_argument("field",type=Path)
    parser.add_argument("-o","--out",type=Path,required=True)
    parser.add_argument("--tolerance",type=float,default=2e-9)
    parser.add_argument("--max-pairs",type=int,default=1000000)
    parser.add_argument("--check",action="store_true",help="recheck existing output instead of computing it")
    args=parser.parse_args()
    report=(verify(args.source,args.target,args.field,args.out) if args.check else
            export(args.source,args.target,args.field,args.out,tolerance=args.tolerance,
                   max_pairs=args.max_pairs))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
