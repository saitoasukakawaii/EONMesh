"""MOPT-35: offline qualification of retained, source-bound PDE benchmark evidence.

Reconstruct mesh-side correctness without rerunning an accepted simulation.
This never qualifies a physical FSI trajectory or independently measures time.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from . import pdeopt
from .bundle import _consistent, _hash
from .config import load_json
from .domains import split
from .partition import _load
from .pde_benchmark import _coordinate_envelope, _digest, _summarize, _work


def _hex_digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def _near(actual, expected):
    return type(actual) in (int,float) and math.isfinite(actual) and math.isclose(
        actual, expected, rel_tol=1e-12, abs_tol=1e-15)


def audit(source, directory):
    """Verify raw coordinates, per-domain receipts and reconstructed summary."""
    source, directory = Path(source), Path(directory)
    report = load_json(directory/"benchmark.json")
    if report.get("schema")!=1 or report.get("retained_coordinates") is not True:
        raise ValueError("qualification requires retained coordinate evidence")
    x,t,r,analysis,tags,anatomy = _load(source)
    identity = _hash(source/"manifest.json")
    if (anatomy is not None or report.get("source_manifest_sha256")!=identity
            or report.get("source_coordinates_sha256")!=_digest(x)
            or report.get("points")!=len(x) or report.get("cells")!=len(t)):
        raise ValueError("qualification source identity mismatch")
    ranks,repeats = report["rank_sweep"],report["repeats"]
    tolerance,threshold = report["relative_tolerance"],report["quality_threshold"]
    if (not isinstance(ranks,list) or not ranks or ranks[0]!=1
            or any(type(n) is not int or not 1<=n<=64 for n in ranks)
            or ranks!=sorted(set(ranks)) or type(repeats) is not int or not 1<=repeats<=10
            or type(tolerance) not in (int,float) or not 0<tolerance<=1e-4
            or type(threshold) not in (int,float) or not 0<=threshold<=1):
        raise ValueError("invalid benchmark qualification controls")
    raw=dict(report["settings"])
    if raw.get("method") not in ("metric-graph","mmpde","tmop-tet4","elliptic-tensor"):
        # Normalized settings include the implicit identity metric even when
        # the input recipe is not allowed to specify a metric.
        if raw.pop("metric",None)!=[1.,1.,1.]:
            raise ValueError("invalid implicit benchmark metric")
    cfg=pdeopt.settings(raw)
    if cfg!=report["settings"] or cfg["ranks"]!=1:
        raise ValueError("invalid canonical benchmark settings")
    expected=[(i+1,n) for i in range(repeats)
              for n in (ranks if i%2==0 else reversed(ranks))]
    rows=report["samples"]
    if len(rows)!=len(expected) or any(
            (row.get("repeat"),row.get("ranks"))!=pair for row,pair in zip(rows,expected)):
        raise ValueError("incomplete or reordered benchmark sample matrix")
    scale=float(np.ptp(x,axis=0).max())
    if not math.isfinite(scale) or scale<=0:
        raise ValueError("invalid source extent")
    domains=split(x,t,r,analysis,tags)
    first=lower=upper=None
    spread=0.
    reconstructed=[]
    for row,(repeat,rank) in zip(rows,expected):
        name=f"coordinates-r{rank:02d}-s{repeat:02d}.npy"
        path=directory/name
        if (row.get("coordinate_file")!=name or not _hex_digest(row.get("coordinate_file_sha256"))
                or path.is_symlink() or _hash(path)!=row["coordinate_file_sha256"]):
            raise ValueError("raw coordinate evidence identity mismatch")
        y=np.load(path,allow_pickle=False)
        if (y.shape!=x.shape or y.dtype.kind!="f" or not np.isfinite(y).all()
                or _digest(y)!=row.get("coordinate_sha256")):
            raise ValueError("invalid retained coordinate evidence")
        a,b=pdeopt.verify_geometry(x,y,t,r,cfg,threshold)
        receipt=row["receipt"]
        if (receipt.get("protocol")!=1 or not _hex_digest(receipt.get("backend_sha256"))
                or receipt.get("settings")!=dict(cfg,ranks=rank)
                or not _consistent(receipt["before"],a.report)
                or not _consistent(receipt["after"],b.report)
                or set(receipt["domains"])!={d.name for d in domains}):
            raise ValueError("benchmark backend receipt mismatch")
        updated=split(y,t,r,b,tags)
        for d0,d1 in zip(domains,updated):
            region=np.full(len(d0.cells),d0.region)
            q0,q1=pdeopt.verify_geometry(d0.points,d1.points,d0.cells,region,cfg,threshold)
            pdeopt._compare_report(receipt["domains"][d0.name],q0,q1,cfg["method"],rank)
        work=_work(receipt)
        if row["work"]!=work:
            raise ValueError("benchmark work counters mismatch")
        if first is None:
            first=y.copy()
            lower,upper=y.copy(),y.copy()
        spread=_coordinate_envelope(lower,upper,y,scale)
        motion=float(np.max(np.abs(y-x))/scale)
        delta=float(np.max(np.abs(y-first))/scale)
        quality=float(b.mean_ratio.min())
        if not all(_near(row[key],value) for key,value in (
                ("relative_motion",motion),("relative_difference",delta),("minimum_mean_ratio",quality))):
            raise ValueError("benchmark geometry diagnostic mismatch")
        reconstructed.append(dict(row,relative_motion=motion,relative_difference=delta,work=work))
    summary=_summarize(reconstructed,ranks,repeats,tolerance,pairwise_spread=spread)
    if not _consistent({k:report[k] for k in summary},summary):
        raise ValueError("benchmark summary mismatch")
    if _hash(source/"manifest.json")!=identity:
        raise ValueError("source changed during qualification")
    reasons=[]
    if len(t)<1000000:
        reasons.append("fewer_than_one_million_cells")
    if not {1,2,4,8}<=set(ranks) or repeats<3:
        reasons.append("insufficient_rank_sweep_or_repeats")
    if not summary["comparable"]:
        reasons.extend(summary["diagnostic_reasons"])
    if report.get("timing_scope")!="end_to_end_optimize_including_partition_io_and_checks":
        reasons.append("unknown_timing_scope")
    host=report.get("host",{})
    threads=host.get("thread_environment",{})
    if (type(host.get("visible_cpus")) is not int or host["visible_cpus"]<max(ranks)
            or any(threads.get(key)!="1" for key in (
                "OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"))):
        reasons.append("uncontrolled_reported_resources")
    return {"format":1,"source_manifest_sha256":identity,
            "benchmark_sha256":_hash(directory/"benchmark.json"),
            "samples_rechecked":len(rows),"cells":len(t),"rank_sweep":ranks,
            "geometry_rechecked":True,"timings_independently_measured":False,
            "mesh_scaling_evidence_eligible":not reasons,"reasons":sorted(set(reasons)),
            "production_fsi_qualified":False,
            "production_fsi_reason":"separate physical trajectory, restart and rollback evidence required",
            **summary}


def main():
    import json

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("benchmark",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.source,args.benchmark),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
