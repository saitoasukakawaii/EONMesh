"""Quality/cost tradeoffs among comparable, independently verified candidates."""
from .config import keys, number


def settings(config):
    keys(config, (), ("min_quality", "min_p05", "max_cells"))
    result = {}
    for name in ("min_quality", "min_p05"):
        v = number(config.get(name, 0), name, positive=False)
        if not 0 <= v <= 1:
            raise ValueError(f"{name} must be in [0,1]")
        result[name] = v
    n = config.get("max_cells")
    if n is not None and (type(n) is not int or n < 1):
        raise ValueError("max_cells must be a positive integer")
    result["max_cells"] = n
    return result


def select(reports, eligible, config):
    """Nondominated (max min, max P05, max mean, min count), with hard budgets.

    Cost is element count, not a measurement of solver time. A feasible
    candidate can still have poor convergence or a bad domain-specific mesh.
    """
    p = settings(config)
    values, rejected = {}, {}
    for name in sorted(eligible):
        q = reports[name]["mean_ratio"]
        n = reports[name]["tetrahedra"]
        reasons = []
        if q["min"] < p["min_quality"]:
            reasons.append("minimum quality below budget")
        if q["p05"] < p["min_p05"]:
            reasons.append("P05 quality below budget")
        if p["max_cells"] is not None and n > p["max_cells"]:
            reasons.append("cell count above budget")
        if reasons:
            rejected[name] = reasons
        else:
            values[name] = (q["min"], q["p05"], q["mean"], -n)
    def dominates(x, y):
        return all(a >= b for a,b in zip(x,y)) and any(a > b for a,b in zip(x,y))
    front = [name for name,x in values.items()
             if not any(dominates(y,x) for other,y in values.items() if other != name)]
    front.sort(key=lambda n: (reports[n]["tetrahedra"],-values[n][0],-values[n][1],-values[n][2],n))
    return {"settings":p,"front":front,"rejected":rejected,
            "dominated":sorted(set(values)-set(front)),
            "quality_first":min(front,key=lambda n:tuple(-v for v in values[n])+(n,)) if front else None,
            "cost_first":front[0] if front else None}
