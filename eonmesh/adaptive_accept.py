"""Explicit, source-linked acceptance of independently verified FSI re-solves."""
from pathlib import Path
import numpy as np
from .bundle import _hash,check
from .config import keys,number,load_json
from .transform import verify
from .fsi_estimate import estimate_fsi


def settings(cfg):
    keys(cfg,(),("min_total_reduction","max_interface_increase","max_region_increase",
                 "max_cell_growth","max_kinematic_jump","min_jacobian"))
    result={k:number(cfg.get(k,d),k,positive=False) for k,d in (
        ("min_total_reduction",0.),("max_interface_increase",0.),("max_region_increase",0.),
        ("max_cell_growth",.5),("max_kinematic_jump",1e-10),("min_jacobian",.01))}
    if (not 0<=result["min_total_reduction"]<1 or any(result[k]<0 for k in
          ("max_interface_increase","max_region_increase","max_cell_growth","max_kinematic_jump"))
            or not 0<result["min_jacobian"]<=1):
        raise ValueError("invalid FSI candidate acceptance controls")
    return result


def decision(before,after,old_cells,new_cells,cfg):
    cfg=settings(cfg)
    if before["settings"]!=after["settings"] or before["estimator"]!=after["estimator"]:
        raise ValueError("candidate and baseline estimator settings differ")
    def total(row):
        a=np.asarray(row["eta_squared"],float)
        if not len(a) or not np.isfinite(a).all() or np.any(a<0):
            raise ValueError("invalid FSI squared indicator")
        return float(a.sum())
    def passes(new,old,limit):
        return new<=old*(1+limit)+1e-14*max(old,1.)
    a,b=total(before),total(after)
    reasons=[]
    if not passes(b,a,-cfg["min_total_reduction"]):reasons.append("total_indicator")
    if not passes(after["components"]["interface_traction"],before["components"]["interface_traction"],
                  cfg["max_interface_increase"]):reasons.append("interface_traction")
    if set(before["per_region_eta_squared"])!={"10","20"} or set(after["per_region_eta_squared"])!={"10","20"}:
        raise ValueError("FSI indicator region set differs")
    for k,v in before["per_region_eta_squared"].items():
        if not passes(after["per_region_eta_squared"][k],v,cfg["max_region_increase"]):
            reasons.append("region_"+k)
    if new_cells>old_cells*(1+cfg["max_cell_growth"]):reasons.append("cell_budget")
    for k in ("max_interface_displacement_jump_m","max_interface_velocity_jump_m_s"):
        if after[k]>cfg["max_kinematic_jump"]:reasons.append(k)
    for k in ("min_fluid_J","min_solid_J"):
        if after[k]<cfg["min_jacobian"]:reasons.append(k)
    return {"format":1,"accepted":not reasons,"reasons":reasons,"settings":cfg,
            "before_total":a,"after_total":b,"old_cells":old_cells,"new_cells":new_cells,
            "scope":"same-state endpoint indicator policy, not a certified error or temporal convergence test"}


def assess(source,derived,before_fluid,before_solid,after_fluid,after_solid,indicator_config,policy):
    """Recompute indicators from the original four VTUs; do not rerun solves."""
    source=Path(source);derived=Path(derived)
    rec=verify(source,derived)
    target=derived/"mesh"
    before=estimate_fsi(source,before_fluid,before_solid,indicator_config)
    after=estimate_fsi(target,after_fluid,after_solid,indicator_config)
    report=decision(before,after,rec["input_tetrahedra"],rec["output_tetrahedra"],policy)
    report.update(source_manifest_sha256=_hash(source/"manifest.json"),
                  target_manifest_sha256=_hash(target/"manifest.json"),
                  transform_sha256=_hash(derived/"transform.json"),
                  baseline_fields=[before["fluid_sha256"],before["solid_sha256"]],
                  candidate_fields=[after["fluid_sha256"],after["solid_sha256"]],
                  selected_manifest_sha256=after["source_manifest_sha256"] if report["accepted"] else before["source_manifest_sha256"])
    return report
