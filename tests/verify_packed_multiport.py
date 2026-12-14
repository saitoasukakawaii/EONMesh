"""MESH-57C: actual packed partition + two-port FSI joint qualification.

The prior standalone physical qualifications are not rerun. A packed
two-rank accepted state is transferred onto a refined four-rank packed
mesh and compared with independent legacy preparation on that target.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from eonmesh.bundle import _hash,_write_json
from eonmesh.native_state import read,transfer
from eonmesh.partition import _load,export_partition
from eonmesh.restart_bridge import pack
from eonmesh.state_conservation import integrals,compare
from eonmesh.transform import transform,verify
from tests.test_multiport_fixture import make_mesh
from tests.verify_multiport_restart import (
    MODELS,KEYS,TOL,solve,circuit,global_difference,
)
from tests.verify_restart_bridge import configuration,invoke,check_steps,difference,PHYSICS


def mpi_json(launcher,ranks,module,args,log):
    command=[str(launcher),"-n",str(ranks),sys.executable,"-m",module,*map(str,args)]
    p=subprocess.run(command,capture_output=True,text=True,timeout=180)
    log.write_text(p.stdout+p.stderr)
    if p.returncode:
        raise RuntimeError(p.stdout+p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])


def prepare_packed(mesh,root,ranks,launcher):
    root.mkdir()
    shards=root/"shards";export_partition(mesh,shards,ranks)
    distributed=root/"distributed"
    mpi_json(launcher,ranks,"eonmesh.parallel_hdf5",["export",shards,distributed],root/"export.log")
    packed=root/"packed"
    receipt=mpi_json(launcher,ranks,"eonmesh.native_partition",["export",distributed,packed],root/"pack.log")
    assert receipt==mpi_json(launcher,ranks,"eonmesh.native_partition",["check",distributed,packed],root/"check.log")
    assert (packed/"partition.h5").is_file() and not list(packed.glob("rank_*.h5"))
    return packed


def prepare(root,launcher):
    root.mkdir(parents=True,exist_ok=False)
    source=make_mesh(root/"geometry")
    p,t,r,a,tags,_=_load(source);face=a.neighbors>=0
    marked=np.unique(np.r_[a.owners[face],a.neighbors[face]])
    derived=root/"derived"
    rec=transform(source,derived,"refine",{"edge_policy":"interface","max_edges":16,"parts":4,"min_quality":.01},
        {"source_manifest_sha256":_hash(source/"manifest.json"),"marked_cell_ids":(marked+1).tolist()})
    assert rec["operations"] and verify(source,derived)==rec
    prepare_packed(source,root/"old",2,launcher)
    prepare_packed(derived/"mesh",root/"new",4,launcher)


def write_case(root,mesh,scheme,reverse=False):
    root.mkdir()
    cfg=configuration(mesh,scheme)
    f=cfg["fsi"];f["steps"]=6;f["pressure_face_history"]=True
    f["domains"]["rcr_outlets"]=[dict(m) for m in (MODELS[::-1] if reverse else MODELS)]
    f["inlet"]={"tag":1,"ramp_time":.006,"flow_rate":{
        "profile":"rectangle","axis":0,"lower":[0,-.5,-.5],"upper":[0,.5,.5],
        "mean":.01,"amplitude":.005,"period":.04}}
    if scheme=="generalized_alpha":
        cfg["time"]["rho_infinity"]=.5
    path=root/"case.json";_write_json(path,cfg)
    return path


def run(root,source,derived,old,new,exe,launcher,scheme):
    root.mkdir()
    target=derived/"mesh";cfg={"scheme":scheme,"rcr_count":2}
    old_run=root/"old";old_case=write_case(old_run,source,scheme)
    ck,log=solve(old_run,exe,launcher,old_case,old,"partial",2,["-stop_after",3])
    check_steps(log,[1,2,3])
    data,fields,initial=read(source,old,ck,cfg)
    assert initial["checkpoint"]["step"]==3 and initial["checkpoint"]["ranks"]==2
    g=initial["global_state"]
    np.testing.assert_array_equal(g["transfer_rcr_ports"][::2],[101,102])
    assert min(abs(x) for x in g["rcr_capacitor"][2::3])>1e-8
    assert abs(g["rcr_capacitor"][0]-g["rcr_capacitor"][3])>1e-6
    assert np.max(np.abs(fields["physical"][:,:3]))>0
    neutral=root/"neutral";receipt=transfer(source,derived,old,ck,cfg,neutral)
    for k in KEYS:
        np.testing.assert_array_equal(receipt["source"]["global_state"][k],g[k])
    before=integrals(*data[:3],fields["physical"],fields["solid_displacement"],**PHYSICS)
    with np.load(neutral/"reference-state.npz",allow_pickle=False) as f:
        after=integrals(f["points"],f["cells"],f["regions"],f["physical"],f["solid_displacement"],**PHYSICS)
    conservation=compare(before,after)

    packed_run=root/"packed";case=write_case(packed_run,target,scheme,reverse=True)
    legacy_run=root/"legacy";legacy_case=write_case(legacy_run,target,scheme,reverse=True)
    legacy_part=legacy_run/"part"
    invoke(exe,launcher,legacy_run,"prepare",["-case",legacy_case,"-prepare",legacy_part,"-parts",4])
    final={};audits={};circuits={}
    for label,folder,case_path,part in (
        ("packed",packed_run,case,new),("legacy",legacy_run,legacy_case,legacy_part),
    ):
        package=folder/"import";pack(target,neutral,part,package)
        for rank in range(4):
            with h5py.File(package/f"transfer_rank{rank}.h5","r") as h:
                for k in KEYS:
                    np.testing.assert_array_equal(h[k][:],g[k])
        out,log=solve(folder,exe,launcher,case_path,part,"continued",4,["-fsi_import_state",package])
        assert "fsi_transfer_import accepted_step=3" in log
        check_steps(log,[4,5,6])
        _,final[label],audits[label]=read(target,part,out,cfg)
        assert audits[label]["checkpoint"]["step"]==6 and audits[label]["checkpoint"]["ranks"]==4
        circuits[label]=circuit(folder,"continued",3,6,g,scheme,audits[label])
    layout_error=max(difference(final["legacy"],final["packed"]),
                     global_difference(audits["legacy"],audits["packed"]))
    assert layout_error<TOL,layout_error

    package=packed_run/"import"
    step4,log=solve(packed_run,exe,launcher,case,new,"step4",4,
                    ["-fsi_import_state",package,"-stop_after",4])
    check_steps(log,[4])
    resumed,log=solve(packed_run,exe,launcher,case,new,"resumed",4,["-restart",step4])
    check_steps(log,[5,6])
    _,again,restarted=read(target,new,resumed,cfg)
    restart_error=max(difference(final["packed"],again),global_difference(audits["packed"],restarted))
    assert restart_error<TOL,restart_error
    assert restarted["checkpoint"]["step"]==6
    assert not list(old.glob("rank_*.h5")) and not list(new.glob("rank_*.h5"))
    row=dict(scheme=scheme,source_ranks=2,target_ranks=4,source_cells=len(data[1]),
        target_cells=audits["packed"]["source_cells"],packed_legacy_state_max_error=layout_error,
        packed_native_restart_max_error=restart_error,initial_rcr={k:g[k] for k in KEYS},
        circuit=circuits,conservation=conservation,physical_continuation_verified=True)
    _write_json(root/"summary.json",row)
    print("packed_multiport_restart",json.dumps(row,allow_nan=False),flush=True)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","solve"))
    p.add_argument("root",type=Path)
    p.add_argument("--solver",type=Path)
    p.add_argument("--mpiexec",default="mpiexec")
    a=p.parse_args();root=a.root.resolve()
    if a.action=="prepare":
        prepare(root,a.mpiexec)
    else:
        if a.solver is None:p.error("solve requires --solver")
        source=root/"geometry"/"mesh";derived=root/"derived"
        assert verify(source,derived)["operations"]
        old=root/"old"/"packed";new=root/"new"/"packed"
        rows=[]
        for scheme in ("bdf2","generalized_alpha"):
            rows.append(run(root/scheme,source,derived,old,new,a.solver.resolve(),a.mpiexec,scheme))
            _write_json(root/"summary.json",dict(schemes=rows))


if __name__=="__main__":
    main()
