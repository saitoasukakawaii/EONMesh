"""MOPT-33: conservative nonnested reference FSI state candidate.

Consume an already audited neutral state with a solver-exported physics
identity. Only interior remeshing with exactly unchanged tagged exterior and
material traces is supported. The native solver must rebuild its own reduced
layout, validate prescribed slots and advance a physical continuation.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import bundle, p1_projection, quality
from .config import keys, load_json, number
from .domains import split
from .native_state import POINT_BASE, ALPHA, BDF, settings as native_settings
from .partition import _load


def settings(cfg):
    keys(cfg,(),("coverage_tolerance","max_pairs","current_volume_tolerance",
                "momentum_relative_tolerance","fluid_divergence_rms_limit",
                "enforce_cellwise_incompressibility","velocity_correction_backend",
                "enforce_pressure_space_incompressibility","enforce_current_momentum",
                "pressure_space_divergence_rms_limit"))
    p={"coverage_tolerance":p1_projection._tolerance(cfg.get("coverage_tolerance",2e-9)),
       "max_pairs":cfg.get("max_pairs",1000000),
       "current_volume_tolerance":number(cfg.get("current_volume_tolerance",1e-8),
                                         "current_volume_tolerance"),
       "momentum_relative_tolerance":None,"fluid_divergence_rms_limit":None,
       "enforce_cellwise_incompressibility":cfg.get("enforce_cellwise_incompressibility",False),
       "velocity_correction_backend":cfg.get("velocity_correction_backend","dense-svd"),
       "enforce_pressure_space_incompressibility":cfg.get("enforce_pressure_space_incompressibility",False),
       "enforce_current_momentum":cfg.get("enforce_current_momentum",False),
       "pressure_space_divergence_rms_limit":None}
    if cfg.get("momentum_relative_tolerance") is not None:
        p["momentum_relative_tolerance"]=number(cfg["momentum_relative_tolerance"],
                                                "momentum_relative_tolerance")
    if cfg.get("fluid_divergence_rms_limit") is not None:
        p["fluid_divergence_rms_limit"]=number(cfg["fluid_divergence_rms_limit"],
                                              "fluid_divergence_rms_limit")
    if cfg.get("pressure_space_divergence_rms_limit") is not None:
        p["pressure_space_divergence_rms_limit"]=number(cfg["pressure_space_divergence_rms_limit"],
                                                       "pressure_space_divergence_rms_limit")
    if (any(type(p[k]) is not bool for k in ("enforce_cellwise_incompressibility",
                                            "enforce_pressure_space_incompressibility",
                                            "enforce_current_momentum"))
            or (p["enforce_cellwise_incompressibility"] and p["enforce_pressure_space_incompressibility"])
            or p["velocity_correction_backend"] not in ("dense-svd","scipy-minres","petsc-minres")
            or type(p["max_pairs"]) is not int or not 1<=p["max_pairs"]<=100000000
            or p["current_volume_tolerance"]>1e-6
            or (p["momentum_relative_tolerance"] is not None
                and p["momentum_relative_tolerance"]>1e-2)):
        raise ValueError("invalid reference FSI projection controls")
    return p


def _schema(scheme):
    result=dict(POINT_BASE)
    if scheme=="generalized_alpha":
        result.update(ALPHA)
    elif scheme=="bdf2":
        result.update(BDF)
    elif scheme!="backward_euler":
        raise ValueError("unsupported reference FSI scheme")
    return result


def _active(scheme,name):
    physical=slice(0,7) if name=="fluid" else slice(7,10)
    result=[("physical",physical)]
    if name=="solid":
        result.append(("solid_displacement",slice(None)))
    if scheme=="bdf2":
        result.append(("previous_physical",physical))
        if name=="solid":
            result.append(("previous_displacement",slice(None)))
    elif scheme=="generalized_alpha":
        if name=="fluid":
            result.extend((k,slice(None)) for k in ("fluid_rate","mesh_velocity","mesh_acceleration"))
        else:
            result.append(("solid_acceleration",slice(None)))
    return result


def _domains(data):
    x,t,r,a,tags,anatomy=data
    if anatomy is not None or set(r)!={10,20} or len(t)>1000000:
        raise ValueError("reference projection requires pure conforming elastic FSI Tet4 <=1M cells")
    return {d.name:d for d in split(x,t,r,a,tags)}


def _boundary(d):
    """Geometric face identity includes material-side boundary tag."""
    xyz=[tuple(map(float,p)) for p in d.points]
    ids=np.unique(d.faces)
    nodes={xyz[i]:int(i) for i in ids}
    if len(nodes)!=len(ids):
        raise ValueError("ambiguous material boundary coordinates")
    faces={(int(tag),tuple(sorted(xyz[i] for i in face)))
           for face,tag in zip(d.faces,d.tags)}
    if len(faces)!=len(d.faces):
        raise ValueError("duplicate material boundary face")
    return nodes,faces


def _fixed(old,new):
    a,af=_boundary(old);b,bf=_boundary(new)
    if a.keys()!=b.keys() or af!=bf:
        raise ValueError("nonnested FSI projection requires unchanged exact tagged material traces")
    ids=np.array(sorted(b.values()),dtype=np.intp)
    match=np.array([a[tuple(new.points[i])] for i in ids],dtype=np.intp)
    return ids,match


def _validated_fields(data,fields,scheme,tolerance):
    schema=_schema(scheme)
    if set(fields)!=set(schema):
        raise ValueError("unexpected neutral FSI field schema")
    result={}
    for k,width in schema.items():
        v=np.asarray(fields[k])
        if v.shape!=(len(data[0]),width) or v.dtype.kind!="f" or not np.isfinite(v).all():
            raise ValueError("invalid neutral FSI field "+k)
        result[k]=v
    active=_domains(data)
    shared=np.intersect1d(active["fluid"].global_ids,active["solid"].global_ids)
    if not len(shared):
        raise ValueError("missing conforming FSI trace")
    pairs=[("physical","solid_displacement")]
    if scheme=="bdf2":
        pairs.append(("previous_physical","previous_displacement"))
    for x,d in pairs:
        q=result[x][shared]
        if (not np.allclose(q[:,:3],q[:,7:10],rtol=tolerance,atol=tolerance)
                or not np.allclose(q[:,4:7],result[d][shared],rtol=tolerance,atol=tolerance)):
            raise ValueError("FSI endpoint/history trace mismatch")
    # Reject noncanonical inactive input rather than silently discarding
    # material extension data that a native solver may consider prescribed.
    for name,d in active.items():
        mask=np.ones(len(data[0]),dtype=bool);mask[d.global_ids]=False
        for k,slot in _active(scheme,name):
            if np.any(np.abs(result[k][mask,slot])>tolerance):
                raise ValueError("nonzero inactive source or target FSI slot")
    return result


def _fluid_divergence(points,cells,velocity,volumes):
    """Exact cellwise P1 divergence in current coordinates, not reference ones."""
    # Solve edge-row systems for the spatial gradient; the trace is div(u).
    # Limit temporary matrices independently of the mesh size.
    total=float(volumes.sum())
    mean=0.;mean_square=0.;maximum=0.
    pressure_weight=np.zeros(len(points))
    pressure_moment=np.zeros(len(points))
    for start in range(0,len(cells),65536):
        stop=min(start+65536,len(cells))
        x=points[cells[start:stop]]
        u=velocity[cells[start:stop]]
        try:
            gradient=np.linalg.solve(x[:,1:]-x[:,:1],u[:,1:]-u[:,:1])
        except np.linalg.LinAlgError as exc:
            raise ValueError("singular current fluid gradient geometry") from exc
        div=np.trace(gradient,axis1=1,axis2=2)
        if not np.isfinite(div).all():
            raise ValueError("nonfinite current fluid divergence")
        weight=volumes[start:stop]/total
        mean+=float(weight@div)
        mean_square+=float(weight@(div*div))
        maximum=max(maximum,float(np.max(np.abs(div))))
        # Integrate N_i div(u) exactly: div(u) is constant on each Tet4.
        # Normalize by lumped current pressure mass to retain inverse-time units.
        np.add.at(pressure_weight,cells[start:stop].ravel(),np.repeat(weight/4,4))
        np.add.at(pressure_moment,cells[start:stop].ravel(),np.repeat(weight*div/4,4))
    rms=float(np.sqrt(mean_square))
    if np.any(pressure_weight<=0) or not np.isfinite(pressure_weight).all():
        raise ValueError("invalid current P1 pressure weights")
    weak=pressure_moment/pressure_weight
    weak_rms=float(np.sqrt(pressure_weight@(weak*weak)))
    weak_max=float(np.max(np.abs(weak)))
    if not np.isfinite([mean,rms,maximum,weak_rms,weak_max]).all():
        raise ValueError("nonfinite current fluid divergence diagnostic")
    return {"mean":mean,"rms":rms,"max_abs":maximum,
            "pressure_p1":{"rms":weak_rms,"max_abs":weak_max}}


def _velocity_correction(points,cells,region,mass,B,free,base,*,saved=None,multipliers=None,
                         backend="dense-svd",divergence_mode="cellwise",target_momentum=None):
    """Bounded serial minimum-mass correction, with independently audited KKT.

    Preserve fixed traces and reference material averages. Optionally enforce
    pointwise cell divergence, all continuous P1 pressure test moments, and/or
    a prescribed current fluid momentum per unit density. Reject incompatible
    equalities instead of relaxing them.
    """
    from scipy.sparse import coo_matrix, eye, kron, vstack
    from . import fsi_sparse_kkt

    if backend not in ("dense-svd","scipy-minres","petsc-minres"):
        raise ValueError("unknown velocity correction backend")
    if divergence_mode not in ("cellwise","pressure-p1","none"):
        raise ValueError("unknown velocity divergence constraint")
    if divergence_mode=="none" and target_momentum is None:
        raise ValueError("velocity correction requires a physical constraint")
    if target_momentum is not None:
        target_momentum=np.asarray(target_momentum,dtype=float)
        if target_momentum.shape!=(3,) or not np.isfinite(target_momentum).all():
            raise ValueError("invalid prescribed current fluid momentum")
    cell_limit,free_limit=(512,256) if backend=="dense-svd" else (100000,50000)
    if len(cells)>cell_limit or len(free)>free_limit:
        raise ValueError("cellwise incompressibility reference size limit exceeded")
    if base.shape!=(len(points),3) or not np.isfinite(base).all():
        raise ValueError("invalid baseline fluid velocity")
    volumes=quality.analyze(points,cells,region).volumes
    length=float(np.cbrt(volumes.sum()))
    x=points[cells]
    edges=x[:,1:]-x[:,:1]
    try:
        grad=np.linalg.inv(edges).transpose(0,2,1)
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular current fluid correction geometry") from exc
    grad=length*np.concatenate((-grad.sum(axis=1,keepdims=True),grad),axis=1)
    if not np.isfinite(grad).all():
        raise ValueError("nonfinite current fluid constraint")
    # Build scaled divergence rows for free node-major vector DOFs only.
    n=len(free)
    node_to_free=np.full(len(points),-1,dtype=np.intp)
    node_to_free[free]=np.arange(n)
    local=node_to_free[cells]
    rows,vertices=np.nonzero(local>=0)
    cols=(3*local[rows,vertices,None]+np.arange(3)).ravel()
    D=coo_matrix((grad[rows,vertices,:].ravel(),
                  (np.repeat(rows,3),cols)),shape=(len(cells),3*n)).tocsr()
    D.eliminate_zeros()
    # B is the existing normalized reference material average operator.
    # Keep both mass and constraints sparse even during independent readback.
    div=np.einsum("eik,eik->e",grad,base[cells])
    div_bound=np.sum(np.abs(grad),axis=(1,2))
    # W maps cellwise constants to normalized current P1 pressure test moments.
    # Its rows sum to one, including boundary pressure nodes.
    measure=float(volumes.sum())
    weight=volumes/measure
    lumped=np.bincount(cells.ravel(),weights=np.repeat(weight/4,4),minlength=len(points))
    if np.any(lumped<=0) or not np.isfinite(lumped).all():
        raise ValueError("invalid current P1 pressure weights")
    W=coo_matrix((np.repeat(weight/4,4)/lumped[cells.ravel()],
                  (cells.ravel(),np.repeat(np.arange(len(cells)),4))),
                 shape=(len(points),len(cells))).tocsr()
    blocks=[kron(B[:,free],eye(3),format="csr")]
    loads=[np.zeros(3*B.shape[0])]
    if target_momentum is not None:
        from scipy.sparse import csr_matrix
        current_average=csr_matrix(lumped.reshape(1,-1))
        blocks.append(kron(current_average[:,free],eye(3),format="csr"))
        loads.append(target_momentum/measure-lumped@base)
    if divergence_mode=="cellwise":
        blocks.append(D);loads.append(-div)
    elif divergence_mode=="pressure-p1":
        blocks.append(W@D);loads.append(-(W@div))
    C=vstack(blocks,format="csr")
    C.eliminate_zeros()
    h=np.concatenate(loads)
    A=kron(mass[free][:,free],eye(3),format="csr")
    if (saved is None)!=(multipliers is None):
        raise ValueError("incomplete fluid correction evidence")
    if saved is None:
        lam=np.zeros(len(h))
        delta=np.zeros(3*n)
        # Do not feed roundoff-only inconsistent right hand sides into a
        # singular Krylov system. Zero is already the minimum correction
        # when the baseline satisfies every row to this tighter tolerance.
        base_scale=float(np.max(np.abs(base)))
        initial=[np.full(3*B.shape[0],base_scale)]
        if target_momentum is not None:
            initial.append(np.full(3,max(base_scale,float(np.max(np.abs(target_momentum)))/measure)))
        if divergence_mode=="cellwise":
            initial.append(div_bound*base_scale)
        elif divergence_mode=="pressure-p1":
            initial.append((W@div_bound)*base_scale)
        initial_scale=np.concatenate(initial)
        if not np.isfinite(h).all() or not np.isfinite(initial_scale).all():
            raise ValueError("nonfinite velocity correction constraints")
        needs_solve=bool(n and np.any(np.abs(h)>5e-12*initial_scale))
        if needs_solve and backend=="dense-svd":
            try:
                L=np.linalg.cholesky(A.toarray())
                W=np.linalg.solve(L,C.T.toarray()).T
                U,s,Vt=np.linalg.svd(W,full_matrices=False)
                active=s>max(0.,float(s[0]))*1e-12
                if active.any():
                    z=U[:,active].T@h
                    delta=np.linalg.solve(L.T,Vt[active].T@(z/s[active]))
                    lam=-U[:,active]@(z/s[active]**2)
            except np.linalg.LinAlgError as exc:
                raise ValueError("fluid correction factorization failed") from exc
        elif needs_solve:
            delta,lam=fsi_sparse_kkt.solve(A,C,h,backend)
        corrected=base.copy()
        corrected[free]+=delta.reshape(n,3)
    else:
        corrected=np.asarray(saved)
        lam=np.asarray(multipliers)
        if corrected.shape!=base.shape or corrected.dtype.kind!="f":
            raise ValueError("invalid saved corrected velocity")
    fixed=np.setdiff1d(np.arange(len(points)),free)
    if (lam.shape!=h.shape or lam.dtype.kind!="f" or not np.isfinite(lam).all()
            or not np.isfinite(corrected).all()
            or not np.array_equal(corrected[fixed],base[fixed])):
        raise ValueError("invalid fluid correction or fixed trace evidence")
    # Reconstruct the correction from the stored velocities, not the solver
    # intermediates. Audit equality feasibility and free-row stationarity.
    delta=(corrected[free]-base[free]).ravel()
    scale=max(float(np.max(np.abs(base))),float(np.max(np.abs(corrected))))
    residual=C@delta-h
    scales=[np.full(3*B.shape[0],scale)]
    if target_momentum is not None:
        scales.append(np.full(3,max(scale,float(np.max(np.abs(target_momentum)))/measure)))
    if divergence_mode=="cellwise":
        scales.append(div_bound*scale)
    elif divergence_mode=="pressure-p1":
        scales.append((W@div_bound)*scale)
    row_scale=np.concatenate(scales)
    if (not np.isfinite(residual).all() or not np.isfinite(row_scale).all()
            or np.any(np.abs(residual)>5e-10*row_scale)):
        raise ValueError(f"infeasible {divergence_mode} incompressibility/momentum constraints with fixed trace and reference integrals")
    # Reconstruct final divergence from actual corrected velocity. For the
    # weak test, integrate cell moments independently with indexed addition.
    final_div=np.einsum("eik,eik->e",grad,corrected[cells])
    weak=np.zeros(len(points))
    np.add.at(weak,cells.ravel(),np.repeat(weight*final_div/4,4))
    weak/=lumped
    if (not np.isfinite(final_div).all() or not np.isfinite(weak).all()
            or (divergence_mode=="cellwise" and np.any(np.abs(final_div)>5e-10*div_bound*scale))
            or (divergence_mode=="pressure-p1" and np.any(np.abs(weak)>5e-10*(W@div_bound)*scale))):
        raise ValueError("fluid correction final divergence residual failed")
    momentum_error=None
    if target_momentum is not None:
        achieved=(volumes[:,None]*corrected[cells].mean(axis=1)).sum(axis=0)
        momentum_error=float(np.max(np.abs(achieved-target_momentum)))
        if not np.isfinite(momentum_error) or momentum_error>5e-10*scales[1][0]*measure:
            raise ValueError("fluid correction final current momentum residual failed")
    force=A@delta
    reaction=C.T@lam
    stationarity=force+reaction
    stationarity_scale=np.abs(force)+np.abs(reaction)
    if (not np.isfinite(stationarity).all() or not np.isfinite(stationarity_scale).all()
            or np.any(np.abs(stationarity)>5e-9*stationarity_scale+1e-13*scale)):
        raise ValueError("fluid correction KKT stationarity residual failed")
    report={"cells":len(cells),"free_velocity_dofs":3*n,"backend":backend,
            "divergence_mode":divergence_mode,"current_momentum_enforced":target_momentum is not None,
            "max_current_momentum_absolute_error":momentum_error,
            "mass_nonzeros":A.nnz,"constraint_nonzeros":C.nnz,
            "max_scaled_constraint_residual":float(np.max(np.abs(residual))),
            "max_stationarity_residual":float(np.max(np.abs(stationarity))) if n else 0.,
            "max_abs_velocity_correction":float(np.max(np.abs(corrected-base)))}
    return corrected,lam,report


def _physical(data,fields,scheme):
    domains=_domains(data);result={}
    pairs=[("endpoint","physical","solid_displacement")]
    if scheme=="bdf2":
        pairs.append(("previous","previous_physical","previous_displacement"))
    for name,key,disp in pairs:
        state={}
        for domain,d in domains.items():
            q=fields[key][d.global_ids]
            displacement=q[:,4:7] if domain=="fluid" else fields[disp][d.global_ids]
            velocity=q[:,:3] if domain=="fluid" else q[:,7:10]
            region=np.full(len(d.cells),d.region)
            before=quality.analyze(d.points,d.cells,region).volumes
            after=quality.analyze(d.points+displacement,d.cells,region).volumes
            if np.any(after<=0) or not np.isfinite(after).all():
                raise ValueError("nonpositive FSI current cell geometry")
            weights=after if domain=="fluid" else before
            v=velocity[d.cells]
            impulse=(weights[:,None]*v.mean(axis=1)).sum(axis=0)
            absolute=(weights[:,None]*np.abs(v).mean(axis=1)).sum(axis=0)
            kinetic=.5*float(weights@((np.sum(v*v,axis=(1,2))+np.sum(v.sum(axis=1)**2,axis=1))/20))
            state[domain]={"reference_volume":float(before.sum()),
                           "current_volume":float(after.sum()),
                           "min_J":float(np.min(after/before)),
                           "momentum_per_density":impulse.tolist(),
                           "momentum_absolute_scale":absolute.tolist(),
                           "kinetic_energy_per_density":kinetic}
            if any(not np.isfinite(np.asarray(x)).all() for x in state[domain].values()):
                raise ValueError("nonfinite FSI physical integral diagnostic")
            if domain=="fluid":
                state[domain]["velocity_divergence"]=_fluid_divergence(
                    d.points+displacement,d.cells,velocity,after)
        result[name]=state
    return result


def _physical_gate(before,after,p):
    errors={}
    for name,a in before.items():
        errors[name]={}
        for domain,q in a.items():
            z=after[name][domain]
            dv=abs(z["current_volume"]/q["current_volume"]-1)
            if dv>p["current_volume_tolerance"]:
                raise ValueError("nonnested FSI current material volume changed")
            dm=np.abs(np.array(z["momentum_per_density"])-q["momentum_per_density"])
            scale=np.maximum(q["momentum_absolute_scale"],z["momentum_absolute_scale"])
            relative=np.divide(dm,scale,out=np.zeros_like(dm),where=scale>0)
            if (not np.isfinite(relative).all() or
                    (p["momentum_relative_tolerance"] is not None
                     and np.any(relative>p["momentum_relative_tolerance"]))):
                raise ValueError("nonnested FSI momentum diagnostic exceeded configured gate")
            errors[name][domain]={"current_volume_relative_error":float(dv),
                "momentum_absolute_scale_relative_error":float(relative.max()),
                "kinetic_energy_per_density_change":z["kinetic_energy_per_density"]-q["kinetic_energy_per_density"]}
            if domain=="fluid":
                old_rms=q["velocity_divergence"]["rms"]
                new_rms=z["velocity_divergence"]["rms"]
                limit=p["fluid_divergence_rms_limit"]
                if limit is not None and new_rms>limit:
                    raise ValueError("nonnested FSI current fluid divergence exceeds configured RMS gate")
                errors[name][domain]["velocity_divergence_rms_change"]=new_rms-old_rms
                weak_rms=z["velocity_divergence"]["pressure_p1"]["rms"]
                weak_limit=p["pressure_space_divergence_rms_limit"]
                if weak_limit is not None and weak_rms>weak_limit:
                    raise ValueError("nonnested FSI P1 pressure test divergence exceeds configured RMS gate")
                errors[name][domain]["pressure_p1_divergence_rms_change"]=(
                    weak_rms-q["velocity_divergence"]["pressure_p1"]["rms"])
                if p["enforce_current_momentum"]:
                    # Independent source/target integral audit, with a shared
                    # roundoff floor for exactly zero source components.
                    source_scale=np.asarray(q["momentum_absolute_scale"])
                    tol=5e-10*source_scale+64*np.finfo(float).eps*float(source_scale.max())
                    if np.any(dm>tol):
                        raise ValueError("nonnested FSI source current momentum conservation failed")
    return {"before":before,"after":after,"errors":errors,
            "scope":"current fluid/reference solid integrals per unit density; exact cellwise current P1 divergence diagnostics, no discrete incompressibility or energy guarantee"}


def project_fields(old,new,fields,scheme,cfg=None,*,state_tolerance=1e-10,saved=None,evidence=None):
    """Project all active components once per material using a shared P1 mass.

    With saved and evidence, recompute retained cross-mass blocks and KKT
    residuals without solving or repeating BVH search. Return neutral fields,
    raw cross-mass evidence, and independent diagnostics.
    """
    p=settings({} if cfg is None else cfg)
    tol=number(state_tolerance,"state_tolerance")
    if tol>1e-8:
        raise ValueError("state tolerance exceeds reference transfer bound")
    source=_validated_fields(old,fields,scheme,tol)
    target_domains=_domains(new);source_domains=_domains(old)
    out={k:np.zeros((len(new[0]),width)) for k,width in _schema(scheme).items()}
    retained={};reports={}
    if (saved is None)!=(evidence is None):
        raise ValueError("offline verification requires both fields and cross-mass evidence")
    if saved is not None:
        saved=_validated_fields(new,saved,scheme,tol)
    for name,a in source_domains.items():
        b=target_domains[name];ids,match=_fixed(a,b)
        slots=_active(scheme,name)
        v=np.column_stack([source[k][a.global_ids,slot] for k,slot in slots])
        fixed=v[match]
        r=np.full(len(a.cells),a.region);s=np.full(len(b.cells),b.region)
        operands=(a.points,a.cells,r,b.points,b.cells,s,v)
        kwargs=dict(fixed_nodes=ids,fixed_values=fixed,tolerance=p["coverage_tolerance"],
                    max_pairs=p["max_pairs"])
        data=p1_projection._inputs(*operands,ids,fixed)
        names=("source_cell","target_cell","blocks","source_coverage","target_coverage")
        enforce=name=="fluid" and any(p[k] for k in ("enforce_cellwise_incompressibility",
                    "enforce_pressure_space_incompressibility","enforce_current_momentum"))
        mode=("cellwise" if p["enforce_cellwise_incompressibility"] else
              "pressure-p1" if p["enforce_pressure_space_incompressibility"] else "none")
        velocity_slots=[("endpoint",0)]
        if scheme=="bdf2":
            velocity_slots.append(("previous",7))
        if saved is None:
            overlap=p1_projection.build_projection(*operands[:6],tolerance=p["coverage_tolerance"],
                                                   max_pairs=p["max_pairs"])
            result,lam,info=p1_projection.project(*operands,overlap=overlap,**kwargs)
        else:
            count=evidence[name+"_candidate_pairs"]
            if count.shape!=() or count.dtype.kind not in "iu" or not 1<=int(count)<=p["max_pairs"]:
                raise ValueError("invalid FSI projection pair receipt")
            overlap=p1_projection.ProjectionMap(*(evidence[name+"_"+k] for k in names),
                                                p["coverage_tolerance"],int(count))
            p1_projection._verify_blocks(data,overlap)
            result=np.column_stack([saved[k][b.global_ids,slot] for k,slot in slots])
            lam=evidence[name+"_multipliers"]
            if enforce:
                final=result.copy()
                for label,offset in velocity_slots:
                    raw=evidence["fluid_"+label+"_baseline_velocity"]
                    if raw.shape!=(len(b.points),3) or raw.dtype.kind!="f":
                        raise ValueError("invalid baseline velocity evidence")
                    result[:,offset:offset+3]=raw
            info=p1_projection._audit_solution(data,p1_projection._system(data,overlap),
                                               result,lam,overlap.tolerance)
        if enforce:
            mass,_,B,required,free,_=p1_projection._system(data,overlap)
            # Reference material integral scale from the original source
            # (not the corrected field, which could inflate its own tolerance).
            source_vol,target_vol=data[6],data[7]
            source_scale=(np.abs(v[a.cells]).mean(axis=1)*source_vol[:,None]).sum(axis=0)/target_vol.sum()
            corrections={}
            for label,offset in velocity_slots:
                slot=slice(offset,offset+3)
                base=result[:,slot].copy()
                key="fluid_"+label
                current=b.points+result[:,offset+4:offset+7]
                momentum=None
                if p["enforce_current_momentum"]:
                    source_current=a.points+v[:,offset+4:offset+7]
                    source_weights=quality.analyze(source_current,a.cells,r).volumes
                    momentum=(source_weights[:,None]*v[a.cells,slot].mean(axis=1)).sum(axis=0)
                corrected,mult,diagnostic=_velocity_correction(current,b.cells,s,mass,B,free,base,
                    saved=None if saved is None else final[:,slot],
                    multipliers=None if saved is None else evidence[key+"_divergence_multipliers"],
                    backend=p["velocity_correction_backend"],divergence_mode=mode,
                    target_momentum=momentum)
                # Coupled correction may introduce roundoff-sized cancellation
                # in a component whose source is identically zero.
                roundoff=64*np.finfo(float).eps*float(source_scale[slot].max())
                if np.any(np.abs(B@corrected-required[:,slot])>
                          (p["coverage_tolerance"]+1e-12)*source_scale[slot]+roundoff):
                    raise ValueError("fluid correction violated source reference integral")
                result[:,slot]=corrected
                retained[key+"_baseline_velocity"]=base
                retained[key+"_divergence_multipliers"]=mult
                corrections[label]=diagnostic
            # Retain the original report key for existing cellwise consumers.
            report_key=("cellwise_incompressibility" if mode=="cellwise" else
                        "pressure_space_incompressibility" if mode=="pressure-p1" else
                        "current_momentum_correction")
            info=dict(info,**{report_key:corrections})
        for k in names:
            retained[name+"_"+k]=getattr(overlap,k)
        retained[name+"_candidate_pairs"]=np.array(overlap.candidate_pairs,dtype=np.int64)
        retained[name+"_multipliers"]=lam
        offset=0
        for k,slot in slots:
            width=source[k][:,slot].shape[1]
            out[k][b.global_ids,slot]=result[:,offset:offset+width]
            offset+=width
        reports[name]=dict(info,trace_nodes=len(ids),
                           field_components=[{"field":k,"components":source[k][:,slot].shape[1]} for k,slot in slots])
    _validated_fields(new,out,scheme,tol)
    if saved is not None:
        if set(evidence)!=set(retained) or any(not np.array_equal(out[k],saved[k]) for k in out):
            raise ValueError("saved FSI inactive slot or cross-mass evidence mismatch")
    diagnostics={"domains":reports,"physical_integrals":_physical_gate(
        _physical(old,source,scheme),_physical(new,out,scheme),p)}
    return out,retained,diagnostics


def _inputs(source,target,neutral):
    original,new=_load(source),_load(target)
    state=neutral/"reference-state.npz"
    report=load_json(neutral/"state.json")
    identity={"source_manifest_sha256":bundle._hash(source/"manifest.json"),
              "target_manifest_sha256":bundle._hash(target/"manifest.json"),
              "source_neutral_receipt_sha256":bundle._hash(neutral/"state.json"),
              "source_neutral_state_sha256":bundle._hash(state)}
    if (report.get("schema")!="eonmesh.neutral-fsi-state" or report.get("native_restart_compatible") is not False
            or report.get("target_manifest_sha256")!=identity["source_manifest_sha256"]
            or report.get("state_sha256")!=identity["source_neutral_state_sha256"]):
        raise ValueError("neutral source identity differs from source mesh")
    native=report["source"];cfg=native_settings(native["settings"])
    if cfg["rcr_count"]:
        raise ValueError("reference FSI projection does not support RCR histories")
    glob=native["global_state"];token=np.asarray(glob.get("transfer_physics_signature",[]))
    if (token.shape!=(2,) or token.dtype.kind not in "iuf" or not np.isfinite(token).all()
            or np.any(token!=np.floor(token)) or np.any(token<0) or np.any(token>2**32-1)):
        raise ValueError("source requires solver-exported physics identity")
    shapes={"rigid":2};scheme=cfg["scheme"]
    if scheme=="bdf2":shapes.update(previous_rigid=2,time_metadata=1)
    if scheme=="generalized_alpha":shapes["time_metadata"]=2
    if set(glob)!=set(shapes)|{"transfer_physics_signature"}:
        raise ValueError("unexpected neutral global history schema")
    for k,n in shapes.items():
        a=np.asarray(glob[k])
        if a.shape!=(n,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError("invalid neutral global history "+k)
    clock=native["checkpoint"]
    if (type(clock["step"]) is not int or clock["step"]<=0
            or number(clock["time"],"time")<=0 or number(clock["next_dt"],"next_dt")<=0):
        raise ValueError("invalid neutral accepted clock")
    if scheme=="bdf2" and not 0<glob["time_metadata"][0]<=clock["time"]:
        raise ValueError("reset or invalid BDF2 history")
    if scheme=="generalized_alpha" and glob["time_metadata"][0]!=1:
        raise ValueError("unready generalized-alpha history")
    with np.load(state,allow_pickle=False) as f:
        schema=_schema(scheme)
        if set(f.files)!={"format","points","cells","regions",*schema} or f["format"].shape!=() or f["format"].item()!=1:
            raise ValueError("invalid source neutral archive")
        if any(not np.array_equal(f[k],v) for k,v in zip(("points","cells","regions"),original[:3])):
            raise ValueError("neutral source geometry differs from source mesh")
        fields={k:f[k] for k in schema}
    return original,new,fields,native,cfg,identity


def _state(path,data,fields):
    np.savez_compressed(path,format=np.array(1),points=data[0],cells=data[1],regions=data[2],**fields)


def export(source,target,neutral,destination,cfg=None):
    source,target,neutral=map(lambda p:Path(p).resolve(strict=True),(source,target,neutral))
    raw=Path(destination).absolute()
    if raw.exists() or raw.is_symlink():
        raise FileExistsError(raw)
    dest=raw.resolve()
    if any(dest==p or p in dest.parents or dest in p.parents for p in (source,target,neutral)):
        raise ValueError("FSI projection output must be separate from inputs")
    p=settings({} if cfg is None else cfg)
    old,new,fields,native,controls,identity=_inputs(source,target,neutral)
    out,evidence,diagnostics=project_fields(old,new,fields,controls["scheme"],p,
                                          state_tolerance=controls["state_tolerance"])
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".fsi-reference-projection-",dir=dest.parent) as temp:
        stage=Path(temp)/"state";stage.mkdir()
        _state(stage/"reference-state.npz",new,out)
        np.savez_compressed(stage/"cross-mass.npz",**evidence)
        receipt={"format":1,"schema":"eonmesh.neutral-fsi-state","method":"nonnested-reference-constrained-P1",
                 "source":native,**identity,"target_points":len(new[0]),"target_cells":len(new[1]),
                 "projection_settings":p,"integrals":diagnostics,
                 "state_sha256":bundle._hash(stage/"reference-state.npz"),
                 "cross_mass_sha256":bundle._hash(stage/"cross-mass.npz"),
                 "native_restart_compatible":False,"requires_solver_import":True,
                 "scope":"interior reference projection candidate; no divergence-free or physical continuation guarantee"}
        bundle._write_json(stage/"state.json",receipt)
        verify(source,target,neutral,stage)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return receipt


def _diagnostic_difference(saved,rebuilt,field_scales):
    """Compare a reference projection receipt after independent numerical audit.

    Only identified floating diagnostics admit a dimensional roundoff floor.
    Geometry, settings, hashes, counts, field identities and the actual
    KKT/conservation acceptance checks are not changed by this comparison.
    """
    eps=256*np.finfo(float).eps

    def physical(side,level,domain):
        return rebuilt["physical_integrals"][side][level][domain]

    def scale(path):
        if path[0]=="domains":
            key=path[-1]
            if key in ("source_max_relative_first_moment_error",
                       "target_max_relative_first_moment_error") or (
                       len(path)==4 and path[2]=="regional_integral_relative_error"):
                return 1.
            if key=="max_free_row_residual":
                return field_scales[path[1]]
        if path[0]=="physical_integrals" and len(path)>=5:
            side,level,domain=path[1:4]
            if side in ("before","after"):
                q=physical(side,level,domain)
                if path[4]=="momentum_per_density" and len(path)==6:
                    # A signed impulse may vanish by cancellation. Its
                    # componentwise absolute integral supplies the scale.
                    return q["momentum_absolute_scale"][path[5]]
                if path[4]=="velocity_divergence" and len(path)>=6:
                    return q["velocity_divergence"]["max_abs"]
            if side=="errors":
                q,z=physical("before",level,domain),physical("after",level,domain)
                key=path[4]
                if key in ("current_volume_relative_error","momentum_absolute_scale_relative_error"):
                    return 1.
                if key=="kinetic_energy_per_density_change":
                    return max(q["kinetic_energy_per_density"],z["kinetic_energy_per_density"])
                if key=="velocity_divergence_rms_change":
                    return max(q["velocity_divergence"]["rms"],z["velocity_divergence"]["rms"])
                if key=="pressure_p1_divergence_rms_change":
                    return max(q["velocity_divergence"]["pressure_p1"]["rms"],
                               z["velocity_divergence"]["pressure_p1"]["rms"])
        return 0.

    def visit(a,b,path):
        if type(a) is not type(b):return path
        if isinstance(b,dict):
            if a.keys()!=b.keys():return path
            for k in b:
                bad=visit(a[k],b[k],path+(k,))
                if bad is not None:return bad
        elif isinstance(b,list):
            if len(a)!=len(b):return path
            for i,(u,v) in enumerate(zip(a,b)):
                bad=visit(u,v,path+(i,))
                if bad is not None:return bad
        elif isinstance(b,float):
            floor=scale(path)
            if (not np.isfinite([a,b,floor]).all() or floor<0
                    or abs(a-b)>1e-12*abs(b)+eps*floor):
                return path
        elif a!=b:return path
        return None

    return visit(saved,rebuilt,())


def _domain_field_scales(old,new,source,target,scheme):
    """Magnitude of the data entering the normalized per-domain mass rows."""
    left,right=_domains(old),_domains(new)
    return {name:max(float(np.max(np.abs(arrays[k][d.global_ids,slot])))
                     for arrays,d in ((source,left[name]),(target,right[name]))
                     for k,slot in _active(scheme,name))
            for name in left}


def verify(source,target,neutral,directory):
    source,target,neutral,directory=map(Path,(source,target,neutral,directory))
    receipt=load_json(directory/"state.json")
    old,new,fields,native,controls,identity=_inputs(source,target,neutral)
    if (receipt.get("format")!=1 or receipt.get("schema")!="eonmesh.neutral-fsi-state"
            or receipt.get("method")!="nonnested-reference-constrained-P1"
            or any(receipt.get(k)!=v for k,v in identity.items())
            or receipt.get("source")!=native or receipt.get("native_restart_compatible") is not False
            or receipt.get("requires_solver_import") is not True
            or receipt.get("target_points")!=len(new[0]) or receipt.get("target_cells")!=len(new[1])
            or receipt.get("state_sha256")!=bundle._hash(directory/"reference-state.npz")
            or receipt.get("cross_mass_sha256")!=bundle._hash(directory/"cross-mass.npz")):
        raise ValueError("invalid FSI reference projection identity")
    with np.load(directory/"reference-state.npz",allow_pickle=False) as f:
        if set(f.files)!={"format","points","cells","regions",*_schema(controls["scheme"])} or f["format"].shape!=() or f["format"].item()!=1:
            raise ValueError("invalid target neutral archive")
        if any(not np.array_equal(f[k],v) for k,v in zip(("points","cells","regions"),new[:3])):
            raise ValueError("target neutral geometry mismatch")
        saved={k:f[k] for k in _schema(controls["scheme"])}
    with np.load(directory/"cross-mass.npz",allow_pickle=False) as f:
        evidence={k:f[k] for k in f.files}
    p=settings(receipt["projection_settings"])
    if p!=receipt["projection_settings"]:
        raise ValueError("noncanonical FSI projection settings")
    _,_,diagnostics=project_fields(old,new,fields,controls["scheme"],p,
        state_tolerance=controls["state_tolerance"],saved=saved,evidence=evidence)
    scales=_domain_field_scales(old,new,fields,saved,controls["scheme"])
    mismatch=_diagnostic_difference(receipt["integrals"],diagnostics,scales)
    if mismatch is not None:
        raise ValueError("FSI projection diagnostic receipt mismatch at "+
                         ("/".join(map(str,mismatch)) or "<root>"))
    if _inputs(source,target,neutral)[-1]!=identity:
        raise ValueError("FSI projection inputs changed during audit")
    return receipt


def main():
    import argparse
    import json

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("target",type=Path)
    parser.add_argument("neutral",type=Path)
    parser.add_argument("-o","--out",type=Path,required=True)
    parser.add_argument("--settings",type=Path)
    parser.add_argument("--check",action="store_true")
    a=parser.parse_args()
    report=(verify(a.source,a.target,a.neutral,a.out) if a.check else
            export(a.source,a.target,a.neutral,a.out,load_json(a.settings) if a.settings else {}))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
