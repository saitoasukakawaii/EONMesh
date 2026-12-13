"""Actual candidate searches; retain all rejections and prove no-remesh cache hits."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from eonmesh.batch import run_batch
from eonmesh.config import load_json
from eonmesh.diagnostics import hotspot_bundle,metric_bundle
from eonmesh.bundle import _write_json

ROOT=Path(__file__).resolve().parents[1]
EXAMPLES=ROOT/"examples"


def branch(root):
    spec=load_json(EXAMPLES/"branch-normal-sweep.json")
    for item in spec["cases"]:
        item["recipe"]=str(EXAMPLES/item["recipe"])
    path=root/"branch-spec.json"; _write_json(path,spec)
    cache=root/"cache"
    result=run_batch(path,root/"normals",cache_dir=cache)
    assert result["cases"]["baseline"]["status"]=="passed",result
    assert result["ranking"],result
    best=result["ranking"][0]
    base=result["cases"]["baseline"]["quality"]["min"]
    worst={}
    for name in ("baseline",best):
        worst[name]=hotspot_bundle(root/"normals"/name,limit=5,threshold=.15)
    _write_json(root/"hotspots.json",worst)
    # Failed candidates are intentionally not reused; only accepted individual
    # bundles are eligible, even if cross-candidate comparison excluded them.
    resume={**spec,"cases":[c for c in spec["cases"]
             if result["cases"][c["name"]]["status"]=="passed"]}
    resume_path=root/"resume-spec.json"; _write_json(resume_path,resume)
    with patch("eonmesh.batch.build",side_effect=AssertionError("verified candidate was remeshed")):
        second=run_batch(resume_path,root/"reused",cache_dir=cache)
    assert all(v["status"]=="passed" and v["cache"]["reused"] for v in second["cases"].values()),second
    return {"ranking":result["ranking"],"baseline_min":base,"best":best,
            "best_min":result["cases"][best]["quality"]["min"],
            "best_relative_gain":result["cases"][best]["quality"]["min"]/base-1,
            "cache_hits":len(second["cases"]),"cases":result["cases"],
            "hotspots":worst}


def adaptive(root):
    cfg=load_json(EXAMPLES/"mmg-fsi.json")
    cfg["centerline"]={"spacing":.2,"min_size":.6,"max_size":1.2,"samples_per_diameter":5}
    cfg["quality"]["min_mean_ratio"]=.03
    recipe=root/"adapt-recipe.json";_write_json(recipe,cfg)
    common={"domain":"fluid","preserve_surface":True,
            "quality_guard":{"on_degradation":"rollback"}}
    cases=[{"name":"baseline","recipe":str(recipe),"adapt":None}]
    for size in (.65,.85,1.05):
        cases.append({"name":f"fluid-uniform-{int(size*100)}","recipe":str(recipe),
                      "adapt":{**common,"mode":"uniform","size":size}})
    for ratio in (1.2,1.5,1.7,2.0):
        cases.append({"name":f"fluid-tensor-{int(ratio*10)}","recipe":str(recipe),
                      "adapt":{**common,"mode":"anisotropic-centerline","axial_ratio":ratio}})
    spec=root/"adapt-spec.json";_write_json(spec,{"version":1,"reference":"baseline","cases":cases,
                                                "max_volume_change":1e-8,"max_patch_area_change":1e-8})
    result=run_batch(spec,root/"adapt",cache_dir=root/"cache")
    assert result["cases"]["baseline"]["status"]=="passed",result
    accepted=0; diagnostics={}
    for name,item in result["cases"].items():
        if name=="baseline" or item["status"]!="passed":continue
        directory=root/"adapt"/name
        receipt=load_json(directory/"adaptation.json")
        from eonmesh.adapt_domain import verify_solid
        from eonmesh.adapt_guard import FILES,read_snapshot
        verify_solid(*(read_snapshot(directory/f) for f in FILES))
        selected=receipt["quality_guard"]["decision"]
        accepted+=int(selected=="accepted")
        diagnostics[name]={"decision":selected,"before":receipt["before"]["regions"],
                           "selected":receipt["after"]["regions"]}
        if "tensor" in name:
            diagnostics[name]["metric"]=metric_bundle(directory)
    assert diagnostics, "no fluid-only candidate produced an independently checked bundle"
    return {"ranking":result["ranking"],"accepted_candidates":accepted,
            "cases":result["cases"],"diagnostics":diagnostics}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    summary={}
    for name,fn in (("branch",branch),("adaptation",adaptive)):
        summary[name]=fn(root)
        _write_json(root/"summary.json",summary)
        item=summary[name]
        if name=="branch":
            print("branch",json.dumps({k:v for k,v in item.items() if k!="hotspots"},allow_nan=False),flush=True)
        else:
            print("adaptation",json.dumps({"ranking":item["ranking"],"accepted_candidates":item["accepted_candidates"],
                  "cases":item["cases"],"decisions":{k:v["decision"] for k,v in item["diagnostics"].items()}},
                  allow_nan=False),flush=True)
    print("Quality candidate evidence and no-remesh cache reuse verified.")


if __name__=="__main__":
    main()
