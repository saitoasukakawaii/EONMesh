"""Source-linked FSI candidate planning and archived-result selection.

Planning builds independently replayable candidates but never starts a
solver. Ranking consumes completed, comparable cold-start EONSim FSI
runs, validates their clocks/fields and recomputes indicators once per
unique mesh. This is not a certified error estimator or transient restart
controller. The caller supplies trusted run artifacts.
"""
import csv
import hashlib
import re
from pathlib import Path,PurePosixPath
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from .bundle import _hash,_write_json,check
from .config import keys,load_json,number
from .partition import _load
from .estimate import mark
from .fsi_estimate import estimate_fsi
from .adaptive_accept import decision,settings as acceptance_settings
from .refine import settings as refinement_settings
from .transform import transform,verify


def _name(value):
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",value) or value=="baseline":
        raise ValueError("invalid or reserved candidate name")
    return value


def _geometry(mesh):
    p,t,r,*_=_load(mesh)
    h=hashlib.sha256()
    for a in (p.astype("<f8"),t.astype("<i8"),r.astype("<i8")):
        h.update(np.asarray(a.shape,dtype="<i8").tobytes())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _marks(data,report,scope,theta):
    p,t,r,a,*_=data
    eta=np.asarray(report["eta_squared"],float)
    if eta.shape!=(len(t),) or not np.isfinite(eta).all() or np.any(eta<0):
        raise ValueError("invalid FSI indicators for planning")
    eligible=np.ones(len(t),dtype=bool)
    if scope=="interface":
        face=a.neighbors>=0
        eligible[:]=False;eligible[np.r_[a.owners[face],a.neighbors[face]]]=True
    elif scope=="interior":
        face=a.neighbors>=0
        eligible[np.r_[a.owners[face],a.neighbors[face]]]=False
    elif scope!="all":raise ValueError("marking scope must be all, interior or interface")
    ids=[];scores=[]
    for region in (10,20):
        q=np.flatnonzero(eligible&(r==region))
        if not len(q) or eta[q].sum()==0:continue
        selected=q[mark(eta[q],theta)]
        ids.extend(selected.tolist())
        # Normalize within each region to avoid one material dominating
        # the order of the finite candidate edge budget.
        scores.extend((eta[selected]/eta[q].sum()).tolist())
    ids=np.asarray(ids,dtype=np.int64);scores=np.asarray(scores)
    return (ids[np.lexsort((ids,-scores))]+1).tolist()


def plan(source,fluid,solid,config,destination):
    keys(config,("indicator","policy","strategies"))
    policy=acceptance_settings(config["policy"])
    strategies=config["strategies"]
    if not isinstance(strategies,list) or not 1<=len(strategies)<=64:
        raise ValueError("plan requires 1 to 64 strategies")
    source=Path(source).resolve(strict=True);dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    if source in dest.resolve().parents or dest.resolve() in source.parents:
        raise ValueError("candidate directory must be separate from source")
    report=estimate_fsi(source,fluid,solid,config["indicator"])
    data=_load(source);identity=report["source_manifest_sha256"];n=len(data[1])
    normalized=[];names=set()
    for row in strategies:
        keys(row,("name","refine"),("scope","theta"))
        name=_name(row["name"])
        if name in names:raise ValueError("duplicate candidate name")
        names.add(name)
        theta=number(row.get("theta",.5),"theta")
        if theta>1:raise ValueError("theta must be <= 1")
        scope=row.get("scope","all")
        if scope not in ("all","interior","interface"):raise ValueError("invalid marking scope")
        normalized.append((name,refinement_settings(row["refine"]),scope,theta))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-fsi-search-") as tmp:
        stage=Path(tmp)/"campaign";stage.mkdir();records={}
        geometries={_geometry(source):"baseline"}
        for name,refine,scope,theta in normalized:
            ids=_marks(data,report,scope,theta)
            row={"settings":refine,"scope":scope,"theta":theta,"marked":len(ids)}
            records[name]=row
            if not ids:row.update(status="no_marks");continue
            target=stage/name
            try:
                rec=transform(source,target,"refine",refine,{"source_manifest_sha256":identity,"marked_cell_ids":ids})
                verify(source,target)
            except (OSError,ValueError,RuntimeError) as exc:
                row.update(status="invalid_candidate",reason=str(exc));continue
            cells=rec["output_tetrahedra"];digest=_geometry(target/"mesh")
            row.update(cells=cells,operations=len(rec["operations"]),geometry_sha256=digest,
                       target_manifest_sha256=rec["output_manifest_sha256"])
            if not rec["operations"]:row.update(status="no_change")
            elif cells>n*(1+policy["max_cell_growth"]):row.update(status="cell_budget")
            elif digest in geometries:row.update(status="duplicate",same_as=geometries[digest])
            else:
                geometries[digest]=name
                row.update(status="ready_for_solve",derived=name)
        result={"format":1,"source_manifest_sha256":identity,"baseline_cells":n,
                "indicator":report["settings"],"policy":policy,
                "baseline_fields":[report["fluid_sha256"],report["solid_sha256"]],
                "strategies":records,"scope":"geometry planning only; no solver invoked"}
        if identity!=_hash(source/"manifest.json"):raise ValueError("source changed during planning")
        _write_json(stage/"plan.json",result)
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        stage.rename(dest)
    return result


def _relative(root,value):
    if not isinstance(value,str) or not value:
        raise ValueError("artifact paths must be nonempty relative strings")
    path=PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("artifact path escapes root")
    root=Path(root).resolve(strict=True)
    actual=(root/Path(*path.parts)).resolve(strict=True)
    if actual!=root and root not in actual.parents:raise ValueError("artifact path escapes root")
    return actual


def _run(root,recorded,mesh,folder,indicator,limit):
    """Validate a specific archived singleton cold-start FSI run."""
    root=Path(root).resolve();mesh=Path(mesh).resolve();folder=Path(folder).resolve()
    def recorded_path(p):
        return str(recorded/PurePosixPath(p.relative_to(root).as_posix()))
    case=folder/"fsi.json";csv_path=folder/"fsi.csv";log=folder/"fsi.log"
    files=[case,csv_path,log,folder/"fsi.vtu",folder/"fsi_solid.vtu"]
    digests={p.name:_hash(p) for p in files}
    cfg=load_json(case)
    if (cfg.pop("mesh")!=recorded_path(mesh/"fluid.msh") or
            cfg.pop("output")!=recorded_path(folder/"fsi.vtu") or
            cfg["fsi"]["domains"].pop("solid_mesh")!=recorded_path(mesh/"solid.msh")):
        raise ValueError("recorded case geometry/output identity differs")
    f=cfg["fsi"]
    if f.get("body")!="elastic" or f.get("material")!="neo_hookean" or f.get("output_interval")!=1:
        raise ValueError("archived selector requires elastic neo_hookean FSI with every-step snapshots")
    for key in ("viscosity","young","poisson"):
        if f.get(key)!=indicator[key]:raise ValueError("indicator material differs from recorded case")
    if "endpoint_momentum" in indicator:
        for key,other in (("fluid_density","density"),("solid_density","solid_density")):
            if indicator["endpoint_momentum"][key]!=f.get(other):
                raise ValueError("indicator density differs from recorded case")
    if type(f.get("steps")) is not int or f["steps"]<1:
        raise ValueError("invalid case step budget")
    text=log.read_text()
    if text.count("status=success")!=1 or "status=failed" in text or "fsi_transfer_import" in text:
        raise ValueError("archived run did not complete as cold-start solve")
    with csv_path.open(newline="") as stream:rows=list(csv.DictReader(stream))
    clock=[];previous=0.;max_mass=0.
    for i,row in enumerate(rows,1):
        step=int(row["step"]);time=float(row["time"]);dt=float(row["accepted_dt"]);order=int(row["time_order"])
        residual=float(row["stage_mass_residual"])
        if step!=i or not np.isfinite([time,dt,residual]).all() or dt<=0 or not np.isclose(time-previous,dt,rtol=1e-12,atol=1e-15):
            raise ValueError("invalid archived accepted clock")
        if not all(np.isfinite(float(row[k])) and float(row[k])>0 for k in
                ("stage_min_fluid_j","stage_min_solid_j","endpoint_min_fluid_j","endpoint_min_solid_j")):
            raise ValueError("invalid accepted geometry")
        clock.append([step,time,dt,order]);previous=time;max_mass=max(max_mass,abs(residual))
    observed=[(int(i),float(t),float(dt)) for i,t,dt in re.findall(
        r"^fsi_step=(\d+) time=([^ ]+) accepted_dt=([^ ]+)",text,re.M)]
    if len(rows)!=f["steps"] or not np.isclose(previous,f["dt"]*f["steps"],rtol=1e-12,atol=1e-15) or observed!=[tuple(v[:3]) for v in clock]:
        raise ValueError("archived log/history clock disagreement")
    if max_mass>limit:raise ValueError("archived mass residual exceeds gate")
    # Tie final field files to the last accepted step rather than trusting
    # an arbitrary VTU that happens to share the reference connectivity.
    for suffix in ("","_solid"):
        series=folder/f"fsi{suffix}.pvd";digests[series.name]=_hash(series)
        data=ET.parse(series).findall(".//DataSet")
        if len(data)!=len(clock):raise ValueError("snapshot series is incomplete")
        for index,(item,state) in enumerate(zip(data,clock),1):
            expected=f"fsi_step{index}{suffix}.vtu"
            if item.attrib.get("file")!=expected or float(item.attrib["timestep"])!=state[1] or item.attrib.get("part")!="0":
                raise ValueError("snapshot clock or file identity differs")
        final=folder/f"fsi_step{len(clock)}{suffix}.vtu"
        digests[final.name]=_hash(final)
        if digests[final.name]!=digests[f"fsi{suffix}.vtu"]:raise ValueError("endpoint field differs from last accepted snapshot")
    estimate=estimate_fsi(mesh,folder/"fsi.vtu",folder/"fsi_solid.vtu",indicator)
    if any(_hash(folder/k)!=v for k,v in digests.items()):
        raise ValueError("archived run changed during assessment")
    return cfg,clock,estimate,{"sha256":digests,"max_stage_mass_residual":max_mass}


def rank(root,spec):
    """Assess completed candidates once; return baseline if all gates fail."""
    root=Path(root).resolve(strict=True)
    keys(spec,("recorded_root","source","baseline_run","indicator","policy","candidates","solver_sha256"),("max_mass_residual",))
    recorded=PurePosixPath(spec["recorded_root"])
    if not recorded.is_absolute() or ".." in recorded.parts:raise ValueError("invalid recorded run root")
    source=_relative(root,spec["source"]);baseline=_relative(root,spec["baseline_run"])
    indicator=spec["indicator"];policy=acceptance_settings(spec["policy"])
    limit=number(spec.get("max_mass_residual",1e-9),"max_mass_residual")
    solver_path=_relative(root,spec["solver_sha256"]);solver=solver_path.read_text().split()[0]
    if not re.fullmatch(r"[0-9a-f]{64}",solver):raise ValueError("invalid recorded solver digest")
    solver_file_hash=_hash(solver_path)
    baseline_cfg,clock,old,base_run=_run(root,recorded,source,baseline,indicator,limit)
    old_cells=check(source)["tetrahedra"]
    candidates=spec["candidates"]
    if not isinstance(candidates,list) or not 1<=len(candidates)<=64:raise ValueError("invalid candidate count")
    records={};geometries={_geometry(source):"baseline"}
    for row in candidates:
        keys(row,("name","derived","run"))
        name=_name(row["name"])
        if name in records:raise ValueError("duplicate candidate name")
        out={};records[name]=out
        try:
            d=_relative(root,row["derived"]);run=_relative(root,row["run"])
            rec=verify(source,d);mesh=d/"mesh"
            digest=_geometry(mesh)
            if digest in geometries:
                out.update(status="duplicate",same_as=geometries[digest]);continue
            cfg,now_clock,new,run_receipt=_run(root,recorded,mesh,run,indicator,limit)
            if cfg!=baseline_cfg or now_clock!=clock:raise ValueError("candidate physics/solver/accepted clock differs")
            gate=decision(old,new,old_cells,rec["output_tetrahedra"],policy)
            out.update(status="accepted" if gate["accepted"] else "rejected",decision=gate,
                       interface_indicator=new["components"]["interface_traction"],run=run_receipt,
                       target_manifest_sha256=rec["output_manifest_sha256"],transform_sha256=_hash(d/"transform.json"),
                       geometry_sha256=digest)
            geometries[digest]=name
        except (OSError,ValueError,RuntimeError,KeyError,ET.ParseError,IndexError,TypeError) as exc:
            out.update(status="invalid",reason=str(exc))
    accepted=[k for k,v in records.items() if v["status"]=="accepted"]
    def score(k):
        v=records[k];d=v["decision"]
        return d["after_total"],v["interface_indicator"],d["new_cells"]
    def dominates(a,b):
        return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
    front=sorted(k for k in accepted if not any(dominates(score(j),score(k)) for j in accepted if j!=k))
    selected=min(front,key=lambda k:(score(k),k)) if front else "baseline"
    if _hash(solver_path)!=solver_file_hash:raise ValueError("recorded solver digest changed")
    return {"format":1,"solver_sha256":solver,"solver_digest_file_sha256":solver_file_hash,
            "source_manifest_sha256":old["source_manifest_sha256"],"accepted_clock":clock,
            "baseline_run":base_run,"baseline_total":float(np.sum(old["eta_squared"])),
            "policy":policy,"candidates":records,"pareto_front":front,"selected":selected,
            "selected_manifest_sha256":old["source_manifest_sha256"] if selected=="baseline" else records[selected]["target_manifest_sha256"],
            "scope":"trusted archived cold-start runs; recompute indicators, never rerun solver; not a certified error bound"}
