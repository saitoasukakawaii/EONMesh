"""Re-use the original recorded FSI CI artifacts; do not invoke a solver."""
import argparse
import copy
import json
from pathlib import Path
from eonmesh.bundle import _write_json,_hash
from eonmesh.fsi_search import plan,rank

CFG={"viscosity":1.,"young":100.,"poisson":.3,"traction_scale_pa":1.,
     "velocity_scale_m_s":.01,"length_scale_m":1.,"theta":.5}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();root=a.archive.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    case=json.loads((root/"fsi-indicator"/"coarse"/"fsi.json").read_text())
    recorded=Path(case["mesh"]).parents[2]
    spec={"recorded_root":str(recorded),"source":"fsi-indicator/mesh",
          "baseline_run":"fsi-indicator/coarse","solver_sha256":"eonsim.sha256","indicator":CFG,"policy":{},
          "candidates":[{"name":"interior","derived":"fsi-indicator/derived","run":"fsi-indicator/refined"},
                        {"name":"interface","derived":"interface-transfer/interface","run":"interface-transfer/resolved"}]}
    result=rank(root,spec)
    assert result["selected"]=="baseline",result
    assert result["candidates"]["interior"]["status"]=="rejected",result
    assert "interface_traction" in result["candidates"]["interior"]["decision"]["reasons"]
    assert result["candidates"]["interface"]["status"]=="rejected",result
    assert "total_indicator" in result["candidates"]["interface"]["decision"]["reasons"]
    _write_json(out/"rank.json",result)
    _write_json(out/"rank-spec.json",spec)
    print("fsi_rank",json.dumps({"selected":result["selected"],"decisions":{k:v["decision"] for k,v in result["candidates"].items()}},allow_nan=False),flush=True)
    source=root/spec["source"];run=root/spec["baseline_run"]
    strategies=[
        {"name":"interior-20","scope":"all","theta":.5,"refine":{"edge_policy":"interior","max_edges":20}},
        {"name":"interface-20","scope":"interface","theta":.7,"refine":{"edge_policy":"interface","max_edges":20}},
        {"name":"both-20","scope":"all","theta":.5,"refine":{"edge_policy":"both","max_edges":20}},
        {"name":"repeat-interior","scope":"all","theta":.5,"refine":{"edge_policy":"interior","max_edges":20}}]
    planned=plan(source,run/"fsi.vtu",run/"fsi_solid.vtu",{"indicator":CFG,"policy":{},"strategies":strategies},out/"planned")
    assert planned["strategies"]["interior-20"]["status"]=="ready_for_solve",planned
    assert planned["strategies"]["repeat-interior"]["status"]=="duplicate",planned
    assert planned["strategies"]["repeat-interior"]["same_as"]=="interior-20"
    print("fsi_plan",json.dumps(planned["strategies"],allow_nan=False),flush=True)
    # Adversarial provenance: a modified accepted clock is not a
    # comparable solve, even with unchanged fields.
    history=root/"fsi-indicator"/"refined"/"fsi.csv";old=history.read_text()
    rows=old.splitlines();fields=rows[-1].split(",");fields[1]="0.011";rows[-1]=",".join(fields)
    try:
        history.write_text("\n".join(rows)+"\n")
        invalid=rank(root,spec)
        assert invalid["candidates"]["interior"]["status"]=="invalid",invalid
        assert invalid["selected"]=="baseline"
    finally:
        history.write_text(old)
    print("No existing PDE solve repeated; archive decisions and candidate planning passed.",flush=True)


if __name__=="__main__":main()
