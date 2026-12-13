"""Resumable serial manufactured-Poisson adaptive solve/estimate/refine cycle.

Each completed level is independently checked and atomically published.
The solver executable and runtime are bound to the immutable run plan.
Unfinished stages are not accepted. Existing valid levels are reused.
This is a manufactured scalar workflow, not an arbitrary solver launcher
or transient FSI restart implementation.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import time
import numpy as np

from .bundle import _hash,_write_json,check
from .cache import _inventory,runtime_identity
from .config import keys,load_json,number
from .estimate import estimate
from .partition import _load
from .prolong import _arrays
from .refine import settings as refine_settings
from .transform import transform,verify


def settings(cfg):
    keys(cfg,("max_levels","max_cells","eta_target"),("diffusivity","theta","refine","timeout_seconds"))
    n=cfg["max_levels"];cap=cfg["max_cells"];timeout=cfg.get("timeout_seconds",300)
    if (type(n) is not int or not 1<=n<=30 or type(cap) is not int or cap<1
            or type(timeout) is not int or not 1<=timeout<=86400):
        raise ValueError("invalid cycle level, cell or time budget")
    theta=number(cfg.get("theta",.5),"theta")
    if theta>1:raise ValueError("theta must be in (0,1]")
    target=number(cfg["eta_target"],"eta_target",positive=False)
    if target<0:raise ValueError("eta_target must be nonnegative")
    return {"max_levels":n,"max_cells":cap,"eta_target":target,
            "diffusivity":number(cfg.get("diffusivity",1.),"diffusivity"),
            "theta":theta,"refine":refine_settings(cfg.get("refine",{})),"timeout_seconds":timeout}


def _source(source):
    p,t,r,a,tags,anatomy=_load(source)
    if set(r)!={10} or anatomy is not None or (source/"prisms.json").exists():
        raise ValueError("manufactured cycle requires a pure single-domain Tet4 mesh")
    if len(t)==0:raise ValueError("empty source mesh")
    return p,t,a,tags


def _case(source,config):
    _,_,_,tags=_source(source)
    return {"mesh":str((source/"fluid.msh").resolve()),"output":"solution.vtu",
            "poisson":{"diffusivity":config["diffusivity"],"exact_solution":"quadratic",
                       "dirichlet_tags":sorted(map(int,set(tags)))},
            "solver":{"relative_tolerance":1e-11,"absolute_tolerance":1e-12,"maximum_iterations":1000}}


def _solution(source,level,config):
    p,t,a,tags=_source(source)
    pf,_=_arrays(level/"solution.vtu",p,t,["u"],[],None,1e-10)
    u=pf["u"].reshape(-1)
    if len(u)!=len(p):raise ValueError("manufactured solution must be scalar")
    boundary=np.unique(a.faces)
    x=p[boundary]
    exact=1+x@np.array([1.,2.,3.])+(x*x)@np.array([1.,2.,3.])
    err=float(np.max(np.abs(u[boundary]-exact)))
    if err>1e-9:raise ValueError("manufactured boundary error exceeds tolerance")
    # Recompute the marking receipt, not the expensive solver.
    marks=estimate(source,level/"solution.vtu",rhs=-12*config["diffusivity"],
                   diffusivity=config["diffusivity"],theta=config["theta"])
    return marks,err


def _execute(exe,stage,timeout):
    with (stage/"solve.log").open("w",encoding="utf8") as out:
        start=time.perf_counter()
        result=subprocess.run([str(exe),"-case",str(stage/"case.json")],cwd=stage,
                              stdout=out,stderr=subprocess.STDOUT,timeout=timeout)
    elapsed=time.perf_counter()-start
    if result.returncode or "status=success" not in (stage/"solve.log").read_text(errors="replace"):
        raise RuntimeError("EONSim did not report successful solve")
    return elapsed


def _verify_level(source,level,config,index):
    receipt=load_json(level/"level.json")
    inventory=_inventory(level)
    inventory.pop("level.json",None)
    if (receipt["format"]!=1 or receipt["index"]!=index or
            receipt["source_manifest_sha256"]!=_hash(source/"manifest.json") or
            receipt["sha256"]!=inventory or receipt["input_cells"]!=check(source)["tetrahedra"] or
            load_json(level/"case.json")!=_case(source,config)):
        raise ValueError("completed adaptive level identity or files changed")
    if "status=success" not in (level/"solve.log").read_text(errors="replace"):
        raise ValueError("recorded solve did not succeed")
    marks,err=_solution(source,level,config)
    if (load_json(level/"marks.json")!=marks or receipt["eta_l2"]!=marks["eta_l2"]
            or receipt["boundary_max_error"]!=err):
        raise ValueError("recorded adaptive indicator differs")
    reason=receipt["stop_reason"]
    next_source=None
    if (level/"derived").exists():
        rec=verify(source,level/"derived")
        if receipt["accepted_edges"]!=len(rec["operations"]) or receipt["candidate_cells"]!=rec["output_tetrahedra"]:
            raise ValueError("recorded adaptive refinement differs")
        if not rec["operations"]:expected="no_eligible_edge"
        elif rec["output_tetrahedra"]>config["max_cells"]:expected="cell_budget"
        else:
            expected=None;next_source=level/"derived"/"mesh"
    else:
        if marks["eta_l2"]<=config["eta_target"]:expected="target"
        elif not marks["marked_cell_ids"]:expected="no_marked_cells"
        elif index+1>=config["max_levels"]:expected="level_budget"
        elif receipt["input_cells"]>=config["max_cells"]:expected="cell_budget"
        else:raise ValueError("missing adaptive candidate")
    if reason!=expected:raise ValueError("adaptive stop reason disagrees with evidence")
    return receipt,next_source


def run(source,destination,executable,config,*,_solver=None):
    cfg=settings(config);source=Path(source).resolve(strict=True)
    root=Path(destination).absolute();exe=Path(executable).resolve(strict=True)
    if not exe.is_file():raise ValueError("solver executable must be a file")
    if root.resolve()==source or root.resolve() in source.parents or source in root.resolve().parents:
        raise ValueError("cycle output and original mesh must be separate")
    _source(source)
    initial=_hash(source/"manifest.json")
    plan={"format":1,"initial_source_manifest_sha256":initial,
          "solver":{"path":str(exe),"sha256":_hash(exe)},"runtime":runtime_identity(),"settings":cfg}
    if root.is_symlink():raise ValueError("invalid cycle root")
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/"plan.json"
    if manifest.exists():
        if load_json(manifest)!=plan:raise ValueError("cycle plan mismatch; choose a new directory")
    else:
        if any(root.iterdir()):raise ValueError("cycle destination must be empty or verified")
        _write_json(manifest,plan)
    # Exclusive invocation lock. A crash may leave a lock; remove it only
    # after confirming no other invocation is active.
    lock=root/".active"
    with lock.open("x") as handle:handle.write("exclusive cycle invocation\n")
    receipts=[];reused=0;current=source
    try:
        expected_levels={f"level-{i:04d}" for i in range(cfg["max_levels"])}
        if any(p.name not in expected_levels|{"plan.json",".active","summary.json"} for p in root.iterdir()):
            raise ValueError("unexpected cycle output files")
        for index in range(cfg["max_levels"]):
            level=root/f"level-{index:04d}"
            if level.exists():
                rec,next_source=_verify_level(current,level,cfg,index);reused+=1
            else:
                if any((root/f"level-{j:04d}").exists() for j in range(index+1,cfg["max_levels"])):
                    raise ValueError("noncontiguous completed levels")
                with TemporaryDirectory(dir=root.parent,prefix=".eonmesh-cycle-") as tmp:
                    stage=Path(tmp)/"level";stage.mkdir()
                    identity=_hash(current/"manifest.json")
                    _write_json(stage/"case.json",_case(current,cfg))
                    elapsed=(_solver or _execute)(exe,stage,cfg["timeout_seconds"])
                    marks,err=_solution(current,stage,cfg)
                    _write_json(stage/"marks.json",marks)
                    cells=check(current)["tetrahedra"]
                    reason=None;edges=0;candidate=None
                    if marks["eta_l2"]<=cfg["eta_target"]:reason="target"
                    elif not marks["marked_cell_ids"]:reason="no_marked_cells"
                    elif index+1>=cfg["max_levels"]:reason="level_budget"
                    elif cells>=cfg["max_cells"]:reason="cell_budget"
                    else:
                        rec=transform(current,stage/"derived","refine",cfg["refine"],marks)
                        candidate=rec["output_tetrahedra"];edges=len(rec["operations"])
                        if not edges:reason="no_eligible_edge"
                        elif candidate>cfg["max_cells"]:reason="cell_budget"
                    if identity!=_hash(current/"manifest.json") or plan["solver"]["sha256"]!=_hash(exe) or plan["runtime"]!=runtime_identity():
                        raise ValueError("solver, mesh or runtime changed during adaptive level")
                    rec={"format":1,"index":index,"source_manifest_sha256":identity,
                         "input_cells":cells,"eta_l2":marks["eta_l2"],"boundary_max_error":err,
                         "solve_seconds":elapsed,"accepted_edges":edges,"candidate_cells":candidate,
                         "stop_reason":reason,"sha256":_inventory(stage)}
                    _write_json(stage/"level.json",rec)
                    _verify_level(current,stage,cfg,index)
                    stage.rename(level)
                rec,next_source=_verify_level(current,level,cfg,index)
            receipts.append(rec)
            if next_source is None:
                if any((root/f"level-{j:04d}").exists() for j in range(index+1,cfg["max_levels"])):
                    raise ValueError("unexpected levels after stop")
                break
            current=next_source
        result={"format":1,"levels":[{k:v for k,v in rec.items() if k!="sha256"} for rec in receipts],
                "reused_levels":reused,"stop_reason":receipts[-1]["stop_reason"],
                "scope":"manufactured scalar residual loop, no transient restart or guaranteed error bound"}
        with TemporaryDirectory(dir=root,prefix=".summary-") as tmp:
            file=Path(tmp)/"summary.json";_write_json(file,result);file.replace(root/"summary.json")
        return result
    finally:
        lock.unlink()
