"""Mesh-family cost/error receipts; no formal convergence claim for FSI QoIs."""
from math import isfinite,log
from .config import number


def assess(levels,*,min_l2_order=1.5,min_h1_order=.7):
    """Manufactured P1 scalar family: h must decrease and error must converge."""
    if not isinstance(levels,list) or len(levels)<3:
        raise ValueError("at least three measured mesh levels required")
    min_l2_order=number(min_l2_order,"min_l2_order")
    min_h1_order=number(min_h1_order,"min_h1_order")
    rows=[]
    for level in levels:
        for k in ("h","l2_error","h1_error","solve_seconds"):
            number(level[k],k)
        if type(level["tetrahedra"]) is not int or level["tetrahedra"]<=0:
            raise ValueError("invalid level cell count")
        row=dict(level)
        if rows:
            prev=rows[-1]
            if row["h"]>=prev["h"] or row["tetrahedra"]<=prev["tetrahedra"]:
                raise ValueError("mesh family must increase cells and decrease h")
            ratio=prev["h"]/row["h"]
            row["l2_order"]=log(prev["l2_error"]/row["l2_error"])/log(ratio)
            row["h1_order"]=log(prev["h1_error"]/row["h1_error"])/log(ratio)
        rows.append(row)
    passed=all(r["l2_order"]>=min_l2_order and r["h1_order"]>=min_h1_order for r in rows[1:])
    return {"format":1,"levels":rows,"min_l2_order":min_l2_order,
            "min_h1_order":min_h1_order,"passed":passed,
            "scope":"manufactured P1 scalar convergence, measured wall clock solve cost"}


def qoi_comparison(levels,fields):
    """Compare to finest observed level, not an exact solution or GCI."""
    if len(levels)<3 or any(b["tetrahedra"]<=a["tetrahedra"] for a,b in zip(levels,levels[1:])):
        raise ValueError("need at least three increasing cell counts")
    for level in levels:
        number(level["solve_seconds"],"solve_seconds")
        if any(not isfinite(level[k]) for k in fields):
            raise ValueError("nonfinite QoI")
    finest=levels[-1]
    return {"levels":[{**r,"absolute_difference_to_finest":{k:abs(r[k]-finest[k]) for k in fields}}
                      for r in levels],"scope":"directional refinement; finest computed level is not exact"}
