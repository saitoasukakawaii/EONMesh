"""New mesh algorithms on real synthetic Y and explicit protected cavities."""
import argparse
import json
from pathlib import Path

import numpy as np
from eonmesh.batch import run_batch
from eonmesh.bundle import build,check,_write_json
from eonmesh.config import load_json
from eonmesh.cavity import oriented
from eonmesh.quality import analyze
from eonmesh.transform import transform,verify
from eonmesh.partition import export_partition,check_partition

ROOT=Path(__file__).resolve().parents[1]
EX=ROOT/"examples"


def main(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    spec=load_json(EX/"branch-reference-sweep.json")
    for case in spec["cases"]:case["recipe"]=str(EX/case["recipe"])
    spec["cases"]=[c for c in spec["cases"] if c["name"] in
                   ("baseline","netgen-ref-35-5","netgen-ref-50-2")]
    spec["cases"].append({"name":"curvature-netgen","recipe":str(EX/"branch-fsi.json"),
                           "meshing":{"backend":"netgen","size":.5,"wall_normal_source":"reference",
                           "wall_normal_weighting":"angle","wall_smoothing_iterations":5,
                           "surface_size":{"min_size":.25,"max_size":.65,"angle_deg":25}}})
    spec["pareto"]={"min_quality":.07,"min_p05":.25,"max_cells":40000}
    p=out/"pareto-spec.json";_write_json(p,spec)
    result=run_batch(p,out/"pareto")
    assert result["pareto"]["front"],result
    print("pareto",json.dumps(result,allow_nan=False),flush=True)
    # Keep the selected baseline immutable; verify every derived operation.
    source=out/"pareto"/result["pareto"]["cost_first"]
    repair=transform(source,out/"flips","flips",{"passes":1,"max_operations":100,"target":.15})
    assert verify(source,out/"flips")==repair
    print("flips",json.dumps({"before":repair["input_tetrahedra"],"after":repair["output_tetrahedra"],
                             "operations":len(repair["operations"])},allow_nan=False),flush=True)
    partitions=export_partition(source,out/"rank-files",4,workers=4)
    assert check_partition(source,out/"rank-files")==partitions
    summary={"pareto":result,"flips":repair,"partition":{"parts":4,"cut_faces":partitions["cut_faces"]}}
    _write_json(out/"summary.json",summary)
    # Actual Y branches, with the previously validated centerline extraction settings.
    cfg=load_json(EX/"branch-fsi.json")
    cfg["geometry"]["path"]=str(EX/"branch.obj")
    cfg["centerline"]={"spacing":.1,"min_size":.1,"max_size":.5,"samples_per_diameter":6}
    recipe=out/"branch-metric.json";_write_json(recipe,cfg)
    opts={"mode":"anisotropic-centerline","domain":"fluid","preserve_surface":True,
          "quality_guard":{"on_degradation":"rollback"},"axial_ratio":1.2}
    spec={"version":1,"reference":"base","cases":[
        {"name":"base","recipe":str(recipe),"adapt":None},
        {"name":"nearest","recipe":str(recipe),"adapt":opts},
        {"name":"gaussian","recipe":str(recipe),"adapt":{**opts,"metric_radius":.3}}],
        "max_volume_change":1e-8,"max_patch_area_change":1e-8}
    p=out/"branch-metric-spec.json";_write_json(p,spec)
    result2=run_batch(p,out/"branch-metric")
    assert result2["cases"]["base"]["status"]=="passed",result2
    from eonmesh.diagnostics import metric_bundle
    metrics={}
    for name in ("nearest","gaussian"):
        row=result2["cases"][name]
        if row["status"]=="passed":
            metrics[name]=metric_bundle(out/"branch-metric"/name)
    summary["branch_metric"]={"batch":result2,"diagnostics":metrics}
    _write_json(out/"summary.json",summary)
    print("branch_metric",json.dumps({"cases":result2["cases"],
          "decisions":{k:v["decision"] for k,v in metrics.items()}},allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    main(p.parse_args().out)
