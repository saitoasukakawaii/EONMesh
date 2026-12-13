"""Targeted experiments: retain every rejection without relaxing geometric gates."""
import argparse
import json
from pathlib import Path
from eonmesh.batch import run_batch
from eonmesh.bundle import _write_json
from eonmesh.config import load_json
from eonmesh.diagnostics import hotspot_bundle,metric_bundle

ROOT=Path(__file__).resolve().parents[1]
EX=ROOT/"examples"


def run(out):
    out=out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    spec=load_json(EX/"branch-reference-sweep.json")
    for c in spec["cases"]:
        c["recipe"]=str(EX/c["recipe"])
    p=out/"reference-spec.json";_write_json(p,spec)
    branch=run_batch(p,out/"reference")
    assert branch["cases"]["baseline"]["status"]=="passed",branch
    assert branch["ranking"],branch
    best=branch["ranking"][0]
    baseline=branch["cases"]["baseline"]["quality"]["min"]
    result={"branch":{"best":best,"baseline_min":baseline,
                      "best_min":branch["cases"][best]["quality"]["min"],
                      "ranking":branch["ranking"],"cases":branch["cases"],
                      "netgen_passed":[k for k in branch["ranking"] if k.startswith("netgen")]}}
    for name in set(("baseline",best)):
        _write_json(out/(name+"-hotspots.json"),hotspot_bundle(out/"reference"/name,limit=10))
    _write_json(out/"summary.json",result)
    print("reference",json.dumps(result["branch"],allow_nan=False),flush=True)
    cfg=load_json(EX/"mmg-fsi.json")
    cfg["centerline"]={"spacing":.2,"min_size":.6,"max_size":1.2,"samples_per_diameter":5}
    recipe=out/"tube.json";_write_json(recipe,cfg)
    common={"mode":"anisotropic-centerline","domain":"fluid","preserve_surface":True,
            "quality_guard":{"on_degradation":"rollback"}}
    cases=[{"name":"baseline","recipe":str(recipe),"adapt":None}]
    for ratio in (1.2,1.3,1.4):
        for k in (1,5):
            cases.append({"name":f"tensor-{int(ratio*10)}-k{k}","recipe":str(recipe),
                          "adapt":{**common,"axial_ratio":ratio,"metric_neighbors":k}})
    p=out/"metric-spec.json";_write_json(p,{"version":1,"reference":"baseline","cases":cases,
                         "max_volume_change":1e-8,"max_patch_area_change":1e-8})
    adapt=run_batch(p,out/"metric")
    assert adapt["cases"]["baseline"]["status"]=="passed",adapt
    decisions={}
    for name in adapt["ranking"]:
        if name=="baseline":continue
        directory=out/"metric"/name
        a=load_json(directory/"adaptation.json")
        decisions[name]={"decision":a["quality_guard"]["decision"],
                         "metric":metric_bundle(directory)}
    assert decisions,"all metric candidate runs failed"
    result["metric"]={"ranking":adapt["ranking"],"cases":adapt["cases"],
                      "decisions":decisions}
    _write_json(out/"summary.json",result)
    print("metric",json.dumps({"ranking":adapt["ranking"],"cases":adapt["cases"],
          "decisions":{k:v["decision"] for k,v in decisions.items()}},allow_nan=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
