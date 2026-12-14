"""Audit actual fixed-tau stabilized pressure rows from pinned FSI evidence.

All three accepted generations are retained in the original source ZIP.
Read their native state and history rather than reconstructing a missing
older state or running the solver again.
"""
import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from eonmesh import stabilized_continuity as sc
from eonmesh.native_state import generation,read
from tests.verify_strict_current_archive import ARCHIVE_SHA256,SOURCE_RUN,ARTIFACT,SOLVER


def maximum(a):
    return float(np.max(np.abs(a)))


def audit(root, *, verify_jacobian=False, verify_pressure_projection=False):
    if (root/"eonsim-commit.txt").read_text().strip()!=SOLVER:
        raise ValueError("pinned solver commit differs")
    root=root/"nonnested";run=root/"source-run";source=root/"source"
    partition=run/"part-2";checkpoint=run/"partial-checkpoint"
    case=json.loads((run/"case.json").read_text())
    fsi=case["fsi"]
    if (case["time"]["scheme"]!="bdf2" or fsi["body"]!="elastic"
            or fsi.get("stabilization_model","volume")!="volume"
            or "stabilization_tau" not in fsi
            or fsi.get("stabilization_time_scale") is not None
            or any(k in fsi["domains"] for k in ("rcr_outlet","rcr_outlets"))):
        raise ValueError("requires pinned conforming BDF2 fixed-tau FSI case")
    native={"scheme":"bdf2","rcr_count":0}
    current,clock=generation(checkpoint)
    paths=[]
    for path in checkpoint.iterdir():
        if path.name.startswith("generation_"):
            _,meta=generation(path)
            paths.append((meta["step"],path))
    paths.sort()
    if [n for n,_ in paths]!=[1,2,3] or paths[-1][1]!=current or clock["step"]!=3:
        raise ValueError("missing accepted BDF2 generation history")
    with (run/"partial.csv").open(newline="") as stream:csv_data=list(csv.DictReader(stream))
    if [int(r["step"]) for r in csv_data]!=[1,2,3]:
        raise ValueError("accepted solver CSV steps differ")
    rows={};previous_fields=None;previous_dt=0.;previous_time=0.;previous_receipt=None
    previous_geometry=None
    for (step,path),csv_row in zip(paths,csv_data):
        data,fields,rec=read(source,partition,path,native)
        X,T,regions=data[:3]
        if previous_geometry is not None and any(not np.array_equal(a,b)
                for a,b in zip(previous_geometry,data[:3])):
            raise ValueError("native geometry changed between accepted generations")
        previous_geometry=data[:3]
        if previous_receipt is not None:
            for key in ("physical","solid_displacement"):
                old_key="previous_physical" if key=="physical" else "previous_displacement"
                np.testing.assert_array_equal(fields[old_key],previous_fields[key])
            np.testing.assert_array_equal(rec["global_state"]["transfer_physics_signature"],
                                          previous_receipt["global_state"]["transfer_physics_signature"])
        dt=float(rec["global_state"]["time_metadata"][0])
        time=rec["checkpoint"]["time"]
        if (rec["checkpoint"]["step"]!=step or rec["checkpoint"]["ranks"]!=2
                or dt!=float(csv_row["accepted_dt"]) or time!=float(csv_row["time"])
                or time!=float(csv_row["evaluation_time"])
                or not np.isclose(time-previous_time,dt,rtol=0,atol=1e-15)):
            raise ValueError("accepted BDF2 clock or history differs")
        physical=fields["physical"];accepted=fields["previous_physical"]
        older=None if previous_fields is None else previous_fields["previous_physical"]
        rate,order=sc.bdf_rate(physical,accepted,dt,older=older,previous_dt=previous_dt)
        if order!=int(csv_row["time_order"]):raise ValueError("BDF integration order differs")
        # Extract the complete fluid submesh, retaining all pressure rows,
        # including inlet, outlet and fluid/solid interface nodes.
        cells=T[regions==10];ids=np.unique(cells)
        local=np.full(len(X),-1,dtype=np.int64);local[ids]=np.arange(len(ids))
        x=X[ids]+physical[ids,4:7]
        r=sc.pressure_rows(x,local[cells],physical[ids,:3],physical[ids,3],
                          rate[ids,:3],rate[ids,4:7],density=fsi["density"],tau=fsi["stabilization_tau"])
        g,s,total=(maximum(r[k]) for k in ("galerkin","pspg","residual"))
        scale=max(g,s)
        if not (g>1e-8 and s>1e-8 and total<1e-10 and total/scale<1e-9):
            raise ValueError("stabilized pressure-row cancellation failed")
        if abs(float(r["pspg"].sum()))>1e-12*float(np.abs(r["pspg"]).sum()):
            raise ValueError("PSPG constant-test identity failed")
        # Independently compare the divergence integral and current volume
        # to the solver's archived diagnostic CSV.
        net=float(r["galerkin"].sum())
        np.testing.assert_allclose(net,float(csv_row["endpoint_divergence"]),rtol=0,atol=1e-12)
        np.testing.assert_allclose(float(r["cell_volume"].sum()),float(csv_row["endpoint_volume"]),
                                   rtol=1e-12,atol=0)
        rows[str(step)]=dict(time=time,accepted_dt=dt,time_order=order,fluid_cells=len(cells),
            fluid_pressure_rows=len(ids),max_abs_weak_divergence_row=g,max_abs_pspg_row=s,
            max_abs_stabilized_row=total,relative_row_residual=total/scale,
            stabilized_row_l2=float(np.linalg.norm(r["residual"])),
            max_abs_pspg_inertia=maximum(r["pspg_inertia"]),
            max_abs_pspg_advection=maximum(r["pspg_advection"]),
            max_abs_pspg_pressure=maximum(r["pspg_pressure"]),
            net_flux=net,solver_full_residual=float(csv_row["residual"]),
            checkpoint=rec["checkpoint"])
        if verify_jacobian:
            from tests.stabilized_archive_tangent import check_tangent

            def endpoint_rate(du,dx):
                shifted=physical.copy()
                shifted[ids,:3]+=du
                shifted[ids,4:7]+=dx
                v,o=sc.bdf_rate(shifted,accepted,dt,older=older,previous_dt=previous_dt)
                if o!=order:raise ValueError("perturbed BDF integration order differs")
                return v[ids,:3],v[ids,4:7]

            args=(x,local[cells],physical[ids,:3],physical[ids,3],rate[ids,:3],rate[ids,4:7])
            controls=dict(density=fsi["density"],tau=fsi["stabilization_tau"])
            rows[str(step)]["tangent"]=check_tangent(
                args,controls,dt=dt,previous_dt=previous_dt,order=order,
                seed=5800+step,endpoint_rate=endpoint_rate)
        if verify_pressure_projection:
            from tests.stabilized_archive_projection import check_projection
            args=(x,local[cells],physical[ids,:3],physical[ids,3],rate[ids,:3],rate[ids,4:7])
            controls=dict(density=fsi["density"],tau=fsi["stabilization_tau"])
            rows[str(step)]["pressure_projection"]=check_projection(args,controls,seed=58100+step)
        previous_fields,previous_receipt,previous_dt,previous_time=fields,rec,dt,time
    return dict(format=1,source_run=SOURCE_RUN,artifact_id=ARTIFACT,artifact_sha256=ARCHIVE_SHA256,
                solver_commit=SOLVER,scheme="bdf2",density=fsi["density"],tau=fsi["stabilization_tau"],
                rows=rows,stabilized_pressure_rows_verified=True,physical_case_rerun=False,
                archived_fixed_tau_tangent_verified=verify_jacobian,
                archived_pressure_only_projection_verified=verify_pressure_projection,
                strict_current_feasible=False,physical_continuation_verified=False,
                scope="source uncondensed fixed-tau P1/P1 ALE pressure rows; not a target transfer or full FSI residual audit")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--jacobian",action="store_true",help="also verify the fixed-tau pressure-row tangent")
    p.add_argument("--pressure-projection",action="store_true",help="also verify pressure-only recovery at accepted histories")
    a=p.parse_args()
    if hashlib.sha256(a.archive.read_bytes()).hexdigest()!=ARCHIVE_SHA256:
        raise ValueError("pinned FSI evidence ZIP digest differs")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.archive) as z:z.extractall(root)
        report=audit(root,verify_jacobian=a.jacobian,verify_pressure_projection=a.pressure_projection)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as stream:json.dump(report,stream,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=="__main__":main()
