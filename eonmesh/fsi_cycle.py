"""Resumable native-checkpoint FSI adaptation over accepted time windows.

Every candidate and the original-mesh control starts from exactly the same
audited accepted checkpoint. No candidate can mutate that checkpoint.
Completed attempts are immutable and independently read back on resume.
Initial scope: fixed-step conforming elastic Tet4, analytic circular inlet,
no RCR, event resets, nonnested remap or packed-partition checkpoint input.
"""
import copy
import csv
import json
import math
import os
import re
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .bundle import _hash,_write_json,_read
from .cache import _inventory,runtime_identity,_digest
from .config import keys,load_json,number
from .native_state import read,settings as native_settings,transfer,generation,_native_partition,_checkpoint
from .restart_bridge import pack
from .state_conservation import integrals,compare
from .fsi_estimate import indicators,settings as indicator_settings
from .fsi_search import _marks,_geometry,_name
from .adaptive_accept import decision,settings as policy_settings
from .refine import settings as refine_settings
from .transform import transform,verify


def settings(cfg):
    keys(cfg,("stop_steps","strategies","indicator","policy","max_cells"),
         ("timeout_seconds","max_mass_residual","state_tolerance"))
    steps=cfg["stop_steps"]
    if (not isinstance(steps,list) or not 1<=len(steps)<=10000 or
        any(type(s) is not int or s<=0 for s in steps) or steps!=sorted(set(steps))):
        raise ValueError("stop_steps must be strictly increasing positive integers")
    cap=cfg["max_cells"];timeout=cfg.get("timeout_seconds",3600)
    if type(cap) is not int or not 1<=cap<=1000000 or type(timeout) is not int or not 1<=timeout<=86400:
        raise ValueError("invalid cell or timeout budget")
    rows=cfg["strategies"]
    if not isinstance(rows,list) or not 1<=len(rows)<=32:
        raise ValueError("require 1..32 refinement strategies")
    strategies=[];seen=set()
    for row in rows:
        keys(row,("name","refine"),("scope","theta"))
        name=_name(row["name"])
        if name in seen:raise ValueError("duplicate strategy name")
        seen.add(name);scope=row.get("scope","all")
        if scope not in ("all","interior","interface"):raise ValueError("invalid marking scope")
        theta=number(row.get("theta",.5),"theta")
        if theta>1:raise ValueError("theta must be <= 1")
        strategies.append({"name":name,"refine":refine_settings(row["refine"]),"scope":scope,"theta":theta})
    return {"stop_steps":steps,"strategies":strategies,"indicator":indicator_settings(cfg["indicator"]),
            "policy":policy_settings(cfg["policy"]),"max_cells":cap,"timeout_seconds":timeout,
            "max_mass_residual":number(cfg.get("max_mass_residual",1e-9),"max_mass_residual"),
            "state_tolerance":number(cfg.get("state_tolerance",1e-10),"state_tolerance")}


def _case_template(path,mesh,cfg):
    """Deliberately closed self-contained case subset: no external tables."""
    path=Path(path);case=load_json(path)
    keys(case,("mesh","output","fsi","time","solver"))
    f=case["fsi"]
    keys(f,("body","material","density","solid_density","viscosity","young","poisson",
            "dt","steps","pressure","output_interval","stabilization_tau","inlet","domains"))
    d=f["domains"]
    keys(d,("solid_mesh","fluid_region","solid_region","fluid_interface","solid_interface",
            "match_tolerance","pressure_tags","fluid_constraints","mesh_constraints","solid_constraints"))
    if (f["body"]!="elastic" or f["material"]!="neo_hookean" or f["output_interval"]!=1 or
            (d["fluid_region"],d["solid_region"],d["fluid_interface"],d["solid_interface"])!=(10,20,3,13)):
        raise ValueError("unsupported cycle physics or output policy")
    for item,name in ((case["mesh"],"fluid.msh"),(d["solid_mesh"],"solid.msh")):
        if not isinstance(item,str) or (path.parent/item).resolve()!=mesh/name:
            raise ValueError("case must reference the supplied initial bundle")
    inlet=f["inlet"];keys(inlet,("tag","ramp_time","flow_rate"))
    flow=inlet["flow_rate"];keys(flow,("profile","axis","center","radius","mean","amplitude","period"))
    if flow["profile"]!="circle":raise ValueError("only explicit analytic circular inlet is supported")
    keys(case["time"],("scheme",))
    if case["time"]["scheme"] not in ("generalized_alpha","bdf2","backward_euler"):
        raise ValueError("unsupported time scheme")
    if type(f["steps"]) is not int or cfg["stop_steps"][-1]!=f["steps"]:
        raise ValueError("last stop must equal original case step budget")
    for k in ("density","solid_density","viscosity","young","dt"):
        number(f[k],k)
    number(f["poisson"],"poisson",positive=False)
    for k in ("viscosity","young","poisson"):
        if cfg["indicator"][k]!=f[k]:raise ValueError("indicator material differs from case")
    if "endpoint_momentum" in cfg["indicator"]:
        if case["time"]["scheme"]!="generalized_alpha":
            raise ValueError("endpoint momentum requires generalized-alpha algorithmic fields")
        if cfg["indicator"]["endpoint_momentum"]!={"fluid_density":f["density"],"solid_density":f["solid_density"]}:
            raise ValueError("indicator densities differ from case")
    return case


def _material(case):
    f=case["fsi"]
    return {"fluid_density":f["density"],"solid_density":f["solid_density"],
            "young":f["young"],"poisson":f["poisson"]}


def _case(template,mesh,folder):
    case=copy.deepcopy(template)
    case["mesh"]=str(mesh/"fluid.msh")
    case["fsi"]["domains"]["solid_mesh"]=str(mesh/"solid.msh")
    case["output"]=str(folder/"solution.vtu")
    return case


def _state(mesh,partition,checkpoint,native):
    data,fields,audit=read(mesh,partition,checkpoint,native)
    if "transfer_physics_signature" not in audit["global_state"]:
        raise ValueError("checkpoint needs solver -fsi_transfer_export identity")
    return data,fields,audit


def _indicator(data,fields,cfg):
    x=fields["physical"];d=fields["solid_displacement"]
    fluid={"velocity":x[:,:3],"pressure":x[:,3:4],"mesh_displacement":x[:,4:7]}
    solid={"velocity":x[:,7:10],"displacement":d}
    if "endpoint_momentum" in cfg:
        fluid.update(mesh_velocity=fields["mesh_velocity"],fluid_algorithmic_acceleration=fields["fluid_rate"])
        solid["algorithmic_acceleration"]=fields["solid_acceleration"]
    result=indicators(*data[:3],fluid,solid,cfg)
    result.update(settings=cfg,estimator=("exploratory-FSI-endpoint-reference-momentum-traction"
                  if "endpoint_momentum" in cfg else "exploratory-FSI-endpoint-reference-traction-jump"))
    return result


def _clock_close(a,b):
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15)


def _history(folder,start,end,dt,t0,limit,scheme):
    """Check accepted step history against both logs and native clock."""
    log=(folder/"solve.log").read_text(errors="replace")
    if log.count("status=success")!=1 or "status=failed" in log:
        raise ValueError("solver did not report unique success")
    observed=[(int(i),float(t),float(d)) for i,t,d in re.findall(
        r"^fsi_step=(\d+) time=([^ ]+) accepted_dt=([^ ]+)",log,re.M)]
    if [v[0] for v in observed]!=list(range(start+1,end+1)):
        raise ValueError("solver accepted step log differs from window")
    path=folder/f"solution_restart{start}.csv"
    with path.open(newline="") as f:rows=list(csv.DictReader(f))
    if len(rows)!=len(observed):raise ValueError("accepted history length differs")
    mass=0.;clock=[];previous=t0
    for (step,t,d),row in zip(observed,rows):
        v=(int(row["step"]),float(row["time"]),float(row["accepted_dt"]))
        if (v[0]!=step or not _clock_close(v[1],t) or not _clock_close(v[2],d) or
            not _clock_close(t-previous,dt) or not _clock_close(d,dt)):
            raise ValueError("accepted clock/log or fixed-step schedule differs")
        residual=float(row["stage_mass_residual"])
        if not math.isfinite(residual):raise ValueError("nonfinite mass residual")
        mass=max(mass,abs(residual))
        if int(row["time_order"])!=(1 if scheme=="backward_euler" else 2):
            raise ValueError("unexpected temporal order in continuation")
        for k in ("stage_min_fluid_j","stage_min_solid_j","endpoint_min_fluid_j","endpoint_min_solid_j"):
            j=float(row[k])
            if not math.isfinite(j) or j<=0:raise ValueError("invalid accepted deformation")
        previous=t;clock.append([step,t,d])
    if mass>limit:raise ValueError("window mass residual exceeds gate")
    return {"clock":clock,"max_stage_mass_residual":mass,"history_sha256":_hash(path)}


def _safe_state(result,policy):
    for k in ("max_interface_displacement_jump_m","max_interface_velocity_jump_m_s"):
        if not math.isfinite(result[k]) or result[k]>policy["max_kinematic_jump"]:
            raise ValueError("endpoint kinematic gate failed: "+k)
    for k in ("min_fluid_J","min_solid_J"):
        if not math.isfinite(result[k]) or result[k]<policy["min_jacobian"]:
            raise ValueError("endpoint geometry gate failed: "+k)


def _execute(executable,mpiexec,ranks,args,log,timeout):
    cmd=[str(executable),*map(str,args)]
    if ranks>1:cmd=[str(mpiexec),"-n",str(ranks),*cmd]
    with log.open("x",encoding="utf8") as stream:
        # A separate POSIX process group allows a bounded MPI timeout
        # to terminate the launcher and local children, not just Python.
        proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,start_new_session=(os.name=="posix"))
        try:status=proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name=="posix":
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
            else:proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name=="posix":
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                else:proc.kill()
                proc.wait()
            raise RuntimeError("solver invocation timed out")
    if status or log.read_text(errors="replace").count("status=success")!=1:
        raise RuntimeError(f"solver invocation failed; see {log.name}")


def _atomic(path,obj):
    temporary=path.with_name(path.name+".tmp")
    _write_json(temporary,obj);temporary.replace(path)


def _archive_incomplete(folder):
    # Only incomplete attempts may be retried. Completed corruption is
    # fatal and must be investigated rather than silently recomputed.
    root=folder.parent/".incomplete";root.mkdir(exist_ok=True)
    for n in range(1,100000):
        target=root/f"{folder.name}-{n:05d}"
        if not target.exists():
            folder.rename(target);return
    raise ValueError("too many incomplete attempts")


def _inventory_without_receipt(folder):
    inventory=_inventory(folder);inventory.pop("job.json",None)
    return inventory


def _finish(folder,identity,record):
    result={"format":1,"input":identity,**record,"sha256":_inventory_without_receipt(folder)}
    _atomic(folder/"job.json",result)
    return result


def _selection(base,rows,policy):
    """Choose only fully validated candidates; preserve original on failure."""
    result={}
    for name,row in rows.items():
        if row["status"]!="completed":
            result[name]={"status":row["status"],"reason":row.get("reason",row.get("same_as"))}
            continue
        gate=decision(base["indicator"],row["indicator"],base["cells"],row["cells"],policy)
        result[name]={"status":"accepted" if gate["accepted"] else "rejected","decision":gate,
                      "interface_indicator":row["indicator"]["components"]["interface_traction"]}
    eligible=[k for k,v in result.items() if v["status"]=="accepted"]
    def score(k):
        v=result[k];d=v["decision"]
        return d["after_total"],v["interface_indicator"],d["new_cells"]
    def dominates(a,b):
        return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
    front=sorted(k for k in eligible if not any(dominates(score(j),score(k)) for j in eligible if j!=k))
    return result,front,min(front,key=lambda k:(score(k),k)) if front else "baseline"


def _validate_complete(folder,row,source,partition,checkpoint,initial,case,native,cfg,end,strategy,seen):
    if row["status"]!="completed":return
    if strategy is None:mesh,part=source,partition
    else:
        derived=folder/"derived";rec=verify(source,derived)
        mesh=derived/"mesh";part=folder/"partition"
        if rec["output_tetrahedra"]!=row["cells"]:raise ValueError("cached candidate cell count differs")
        neutral=load_json(folder/"neutral"/"state.json")
        if (neutral["source"]!=initial[2] or neutral["state_sha256"]!=_hash(folder/"neutral"/"reference-state.npz") or
            neutral["target_manifest_sha256"]!=_hash(mesh/"manifest.json")):
            raise ValueError("cached neutral transfer identity differs")
        digest=_geometry(mesh)
        if digest in seen:raise ValueError("duplicate completed candidate")
        if digest!=row["geometry_sha256"]:raise ValueError("cached candidate geometry differs")
        before=integrals(*initial[0][:3],initial[1]["physical"],initial[1]["solid_displacement"],**_material(case))
        with np.load(folder/"neutral"/"reference-state.npz",allow_pickle=False) as a:
            after=integrals(a["points"],a["cells"],a["regions"],a["physical"],a["solid_displacement"],**_material(case))
        if compare(before,after)!=row["conservation"]:raise ValueError("cached physical integral receipt differs")
    if load_json(folder/"case.json")!=_case(case,mesh,folder):raise ValueError("cached case differs")
    observed=_endpoint(folder,mesh,part,initial,case,native,cfg,end)
    for k in ("cells","audit","indicator","history","snapshots"):
        if observed[k]!=row[k]:raise ValueError("cached endpoint differs: "+k)


def _audit_snapshots(folder,stem,partition,checkpoint,native):
    """Independent VTU/PVTU vs native checkpoint field/identity audit.

    EONSim writes rank pieces with all local nodes and only the physical
    domain's owned cells. Compare active nodal fields, geometry and exact
    native cell order; verify the PVTU piece set, never concatenate
    ghost nodes or mistake an inactive domain value for a physical value.
    """
    gen,clock=generation(checkpoint);ranks=clock["ranks"]
    report={"pieces":{},"max_field_absolute_error":0.,"max_coordinate_absolute_error":0.}
    for suffix,region in (("",10),("_solid",20)):
        name=stem+suffix
        if ranks>1:
            path=folder/(name+".pvtu")
            root=ET.parse(path).getroot()
            pieces=[e.attrib.get("Source") for e in root.findall("./PUnstructuredGrid/Piece")]
            expected=[f"{name}_rank{i}.vtu" for i in range(ranks)]
            if root.attrib.get("type")!="PUnstructuredGrid" or pieces!=expected:
                raise ValueError("endpoint PVTU piece identities differ")
            report["pieces"][path.name]=_hash(path)
        else:expected=[name+".vtu"]
        for rank,file in enumerate(expected):
            path=folder/file;digest=_hash(path)
            part=_native_partition(partition,rank,ranks)
            fields,_,_=_checkpoint(gen,part,clock,native)
            x=fields["physical"]
            if region==10:
                displacement=x[:,4:7]
                want={"velocity":x[:,:3],"pressure":x[:,3:4],"mesh_displacement":displacement}
                if native["scheme"]=="generalized_alpha":
                    want.update(mesh_velocity=fields["mesh_velocity"],
                        fluid_algorithmic_acceleration=fields["fluid_rate"],
                        mesh_algorithmic_acceleration=fields["mesh_acceleration"])
            else:
                displacement=fields["solid_displacement"]
                want={"velocity":x[:,7:10],"displacement":displacement}
                if native["scheme"]=="generalized_alpha":want["algorithmic_acceleration"]=fields["solid_acceleration"]
            m=_read(path);cells=m.get_cells_type("tetra")
            take=part["regions"]==region
            if (not np.array_equal(cells,part["cells"][take]) or
                not np.array_equal(m.get_cell_data("physical_tag","tetra"),part["regions"][take]) or
                not np.array_equal(m.get_cell_data("mesh_element_id","tetra"),part["cell_ids"][take])):
                raise ValueError("endpoint VTU native cell identities differ")
            for k,v in (("mesh_node_id",part["ids"]),("owner",part["owners"]),("algebra_node_id",part["algebra"])):
                if not np.array_equal(m.point_data[k],v):
                    raise ValueError("endpoint VTU native node identity differs: "+k)
            if m.points.shape!=part["points"].shape:raise ValueError("endpoint coordinate shape differs")
            ids=np.unique(cells)
            if len(ids):
                difference=float(np.max(np.abs(m.points[ids]-(part["points"]+displacement)[ids])))
                if not math.isfinite(difference) or difference>native["coordinate_tolerance_m"]:
                    raise ValueError("endpoint VTU deformation differs")
                report["max_coordinate_absolute_error"]=max(report["max_coordinate_absolute_error"],difference)
            for k,v in want.items():
                a=np.asarray(m.point_data[k],dtype=float).reshape(v.shape)
                if not np.isfinite(a[ids]).all() or not np.allclose(a[ids],v[ids],rtol=1e-12,atol=native["state_tolerance"]):
                    raise ValueError("endpoint VTU checkpoint field differs: "+k)
                if len(ids):
                    report["max_field_absolute_error"]=max(report["max_field_absolute_error"],float(np.max(np.abs(a[ids]-v[ids]))))
            if _hash(path)!=digest:raise ValueError("endpoint VTU changed during audit")
            report["pieces"][file]=digest
    return report


def _endpoint(folder,mesh,part,initial,case,native,cfg,end):
    start=initial[2]["checkpoint"]["step"];t0=initial[2]["checkpoint"]["time"]
    history=_history(folder,start,end,case["fsi"]["dt"],t0,cfg["max_mass_residual"],native["scheme"])
    data,fields,audit=_state(mesh,part,folder/"checkpoint",native)
    clock=audit["checkpoint"]
    if (clock["step"]!=end or not _clock_close(clock["time"],history["clock"][-1][1]) or
            not _clock_close(clock["next_dt"],case["fsi"]["dt"]) or
            audit["global_state"]["transfer_physics_signature"]!=initial[2]["global_state"]["transfer_physics_signature"]):
        raise ValueError("endpoint checkpoint clock or physics identity differs")
    indicator=_indicator(data,fields,cfg["indicator"]);_safe_state(indicator,cfg["policy"])
    snapshots=_audit_snapshots(folder,"solution",part,folder/"checkpoint",native)
    return {"cells":len(data[1]),"audit":audit,"indicator":indicator,"history":history,"snapshots":snapshots}


def _job(folder,source,partition,checkpoint,initial,case,native,cfg,end,strategy,seen,exe,mpi,identity):
    marker=folder/"job.json"
    if marker.is_file():
        row=load_json(marker)
        if row.get("format")!=1 or row.get("input")!=identity or row.get("sha256")!=_inventory_without_receipt(folder):
            raise ValueError("completed FSI attempt identity or files changed: "+str(folder))
        if row["status"] not in ("completed","no_marks","no_change","cell_budget","duplicate","failed"):
            raise ValueError("invalid cached attempt status")
        if strategy is None and row["status"]!="completed":raise ValueError("baseline cannot be skipped")
        _validate_complete(folder,row,source,partition,checkpoint,initial,case,native,cfg,end,strategy,seen)
        if row["status"]=="failed" and "geometry_sha256" in row:
            verify(source,folder/"derived")
            if _geometry(folder/"derived"/"mesh")!=row["geometry_sha256"] or row["geometry_sha256"] in seen:
                raise ValueError("cached failed candidate geometry differs")
        if row["status"]=="duplicate" and seen.get(row["geometry_sha256"])!=row["same_as"]:
            raise ValueError("cached duplicate reference differs")
        return row,True
    if folder.exists():_archive_incomplete(folder)
    folder.mkdir()
    start=initial[2]["checkpoint"]["step"];ranks=initial[2]["checkpoint"]["ranks"]
    start_time=time.perf_counter();extra={};mesh=source;part=partition
    try:
        if strategy is not None:
            report=_indicator(initial[0],initial[1],cfg["indicator"])
            ids=_marks(initial[0],report,strategy["scope"],strategy["theta"])
            if not ids:return _finish(folder,identity,{"status":"no_marks"}),False
            derived=folder/"derived"
            rec=transform(source,derived,"refine",strategy["refine"],
                {"source_manifest_sha256":initial[2]["source_manifest_sha256"],"marked_cell_ids":ids})
            verify(source,derived)
            if not rec["operations"]:return _finish(folder,identity,{"status":"no_change"}),False
            n=rec["output_tetrahedra"]
            if n>cfg["max_cells"] or n>len(initial[0][1])*(1+cfg["policy"]["max_cell_growth"]):
                return _finish(folder,identity,{"status":"cell_budget","cells":n}),False
            mesh=derived/"mesh";part=folder/"partition";digest=_geometry(mesh)
            if digest in seen:return _finish(folder,identity,{"status":"duplicate","geometry_sha256":digest,"same_as":seen[digest]}),False
            # Reserve verified geometry before the first solver invocation.
            extra={"geometry_sha256":digest}
            _write_json(folder/"case.json",_case(case,mesh,folder))
            _execute(exe,mpi,1,["-case",folder/"case.json","-prepare",part,"-parts",ranks],
                     folder/"prepare.log",cfg["timeout_seconds"])
            neutral=folder/"neutral"
            receipt=transfer(source,derived,partition,checkpoint,native,neutral)
            if receipt["source"]!=initial[2]:raise ValueError("transfer source checkpoint changed")
            before=integrals(*initial[0][:3],initial[1]["physical"],initial[1]["solid_displacement"],**_material(case))
            with np.load(neutral/"reference-state.npz",allow_pickle=False) as a:
                after=integrals(a["points"],a["cells"],a["regions"],a["physical"],a["solid_displacement"],**_material(case))
            extra={"geometry_sha256":digest,"conservation":compare(before,after)}
            pack(mesh,neutral,part,folder/"import")
            mode=["-fsi_import_state",folder/"import"]
        else:
            _write_json(folder/"case.json",_case(case,mesh,folder))
            mode=["-restart",checkpoint]
        _execute(exe,mpi,ranks,["-case",folder/"case.json","-partition",part,
                 "-checkpoint",folder/"checkpoint","-fsi_transfer_export","-stop_after",end,*mode],
                 folder/"solve.log",cfg["timeout_seconds"])
        if strategy is not None and f"fsi_transfer_import accepted_step={start} " not in (folder/"solve.log").read_text():
            raise ValueError("solver did not report expected neutral import")
        observed=_endpoint(folder,mesh,part,initial,case,native,cfg,end)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError,np.linalg.LinAlgError) as exc:
        if strategy is None:raise
        # Candidate errors are terminal for this plan, never silently
        # accepted or retried. Preserve logs and all partial output.
        return _finish(folder,identity,{"status":"failed","reason":str(exc),**extra}),False
    return _finish(folder,identity,{"status":"completed",**observed,**extra,
                                    "seconds":time.perf_counter()-start_time}),False


def run(source,partition,checkpoint,case_path,executable,mpiexec,config,destination,*,max_windows=None):
    cfg=settings(config)
    source,partition,checkpoint,case_path,exe,mpi=[Path(p).resolve(strict=True)
        for p in (source,partition,checkpoint,case_path,executable,mpiexec)]
    root=Path(destination).absolute()
    if any(root.resolve()==p or p in root.resolve().parents or root.resolve() in p.parents
           for p in (source,partition,checkpoint)):
        raise ValueError("run must be separate from all source artifacts")
    if not exe.is_file() or not mpi.is_file():raise ValueError("solver and MPI launcher must be files")
    if max_windows is not None and (type(max_windows) is not int or max_windows<1):
        raise ValueError("max_windows must be a positive invocation budget")
    case=_case_template(case_path,source,cfg)
    native=native_settings({"scheme":case["time"]["scheme"],"state_tolerance":cfg["state_tolerance"]})
    initial=_state(source,partition,checkpoint,native)
    start=initial[2]["checkpoint"]
    if (start["step"]<=0 or start["step"]>=cfg["stop_steps"][0] or not _clock_close(start["next_dt"],case["fsi"]["dt"]) or
        not _clock_close(start["time"],start["step"]*case["fsi"]["dt"]) or len(initial[0][1])>cfg["max_cells"]):
        raise ValueError("invalid initial checkpoint or cell budget")
    _safe_state(_indicator(initial[0],initial[1],cfg["indicator"]),cfg["policy"])
    plan={"format":1,"source":str(source),"partition":str(partition),"checkpoint":str(checkpoint),
          "initial_audit":initial[2],"case":case,"case_sha256":_hash(case_path),
          "solver":{"path":str(exe),"sha256":_hash(exe)},"mpi":{"path":str(mpi),"sha256":_hash(mpi)},
          "runtime":runtime_identity(),"settings":cfg}
    if root.is_symlink():raise ValueError("invalid run directory")
    root.mkdir(parents=True,exist_ok=True)
    lock=root/".active"
    with lock.open("x") as stream:stream.write("exclusive FSI cycle invocation\n")
    windows=[];reused=0;executed=0;new_windows=0
    try:
        if (root/"plan.json").exists():
            if load_json(root/"plan.json")!=plan:raise ValueError("FSI cycle plan mismatch; choose another directory")
        else:
            if any(p.name!=".active" for p in root.iterdir()):raise ValueError("cycle destination is not empty")
            _atomic(root/"plan.json",plan)
        identity=_digest(plan)
        current=(source,partition,checkpoint)
        for index,end in enumerate(cfg["stop_steps"]):
            folder=root/f"window-{index:04d}"
            if max_windows is not None and new_windows>=max_windows and not (folder/"window.json").is_file():break
            if not (folder/"window.json").is_file():new_windows+=1
            folder.mkdir(exist_ok=True)
            mesh,part,ck=current
            # Re-audit every accepted checkpoint, even when all attempts
            # already have receipts. Never use cached state without readback.
            state=_state(mesh,part,ck,native)
            token={"plan":identity,"input_audit":state[2],"stop":end}
            seen={_geometry(mesh):"baseline"}
            base,hit=_job(folder/"baseline",*current,state,case,native,cfg,end,None,seen,exe,mpi,{**token,"strategy":None})
            reused+=hit;executed+=not hit
            rows={}
            for strategy in cfg["strategies"]:
                name=strategy["name"]
                row,hit=_job(folder/name,*current,state,case,native,cfg,end,strategy,seen,exe,mpi,{**token,"strategy":strategy})
                reused+=hit;executed+=not hit;rows[name]=row
                if row["status"]=="completed":
                    if row["history"]["clock"]!=base["history"]["clock"]:raise ValueError("candidate accepted schedule differs from baseline")
                if row["status"] in ("completed","failed") and "geometry_sha256" in row:
                    seen[row["geometry_sha256"]]=name
            result,front,selected=_selection(base,rows,cfg["policy"])
            chosen=folder/selected;selected_row=base if selected=="baseline" else rows[selected]
            target=mesh if selected=="baseline" else chosen/"derived"/"mesh"
            target_part=part if selected=="baseline" else chosen/"partition"
            next_ck=chosen/"checkpoint"
            record={"format":1,"index":index,"start":state[2]["checkpoint"],"end":selected_row["audit"]["checkpoint"],
                    "baseline_cells":base["cells"],"baseline_total":float(np.sum(base["indicator"]["eta_squared"])),
                    "candidates":result,"pareto_front":front,"selected":selected,
                    "selected_manifest_sha256":_hash(target/"manifest.json"),
                    "selected_checkpoint":str(next_ck.relative_to(root)),
                    "selected_cells":selected_row["cells"],
                    "job_receipts":{k:_hash(folder/k/"job.json") for k in ["baseline",*rows]}}
            if _state(mesh,part,ck,native)[2]!=state[2]:raise ValueError("accepted input changed during window")
            if (_hash(case_path)!=plan["case_sha256"] or _hash(exe)!=plan["solver"]["sha256"] or
                    _hash(mpi)!=plan["mpi"]["sha256"] or runtime_identity()!=plan["runtime"]):
                raise ValueError("cycle runtime or case changed during window")
            if (folder/"window.json").exists():
                if load_json(folder/"window.json")!=record:raise ValueError("completed window selection changed")
            else:_atomic(folder/"window.json",record)
            windows.append(record);current=(target,target_part,next_ck)
            _atomic(root/"summary.json",{"format":1,"windows":windows,"reused_attempts":reused,
                "new_attempts":executed,"finished":len(windows)==len(cfg["stop_steps"]),
                "scope":"fixed-step nested conforming FSI checkpoint windows; exploratory indicator selection"})
        return load_json(root/"summary.json")
    finally:lock.unlink()
