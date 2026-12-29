"""Cellwise Q1 hex quality, measured in mm on the reference cube [0,1]^3.

For a positive certificate use the Bernstein coefficients returned by
centerline_hex.native_check. The face metrics are the worst of all six
Quad4s, including interior faces. Aspect ratio uses all twelve actual edges.
"""

from dataclasses import dataclass

import numpy as np

from .centerline_hex import summary

FACES = np.array(
    [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
)


@dataclass(frozen=True)
class Rule:
    field: str
    op: str
    general: float
    fsi: float
    core_only: bool = False


RULES = (
    Rule("JacobianLowerBound_mm3", ">", 0.0, 0.0),
    Rule("ScaledJacobian", ">=", 0.5, 0.7),
    Rule("EdgeRatio", "<=", 4.0, 3.0, True),
    Rule("Skew", "<=", 0.5, 0.3),
    Rule("Taper", "<=", 0.4, 0.2),
    Rule("Diagonal", ">=", 0.65, 0.8),
    Rule("Stretch", ">=", 0.25, 0.5, True),
    Rule("Condition", "<=", 8.0, 4.0, True),
    Rule("Shape", ">=", 0.3, 0.6, True),
    Rule("Shear", ">=", 0.3, 0.7),
    Rule("Warpage", ">=", 0.9, 0.95),
    Rule("MinAngle", ">=", 45.0, 60.0),
    Rule("MaxAngle", "<=", 135.0, 120.0),
)


def _measure(points, indices, names, kind):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtkIdTypeArray, vtk_to_numpy

    ids = np.ascontiguousarray(indices.ravel(), dtype=np.int64)
    cells = vtk.vtkCellArray()
    cells.SetData(indices.shape[1], numpy_to_vtkIdTypeArray(ids, deep=False))
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points)
    grid.SetCells(vtk.VTK_HEXAHEDRON if kind == "Hex" else vtk.VTK_QUAD, cells)
    quality = vtk.vtkMeshQuality()
    quality.SetInputData(grid)
    for name in names:
        getattr(quality, f"Set{kind}QualityMeasureTo{name}")()
        quality.Update()
        data = quality.GetOutput().GetCellData().GetArray("Quality")
        if data is None or data.GetNumberOfTuples() != len(indices):
            raise ValueError("VTK failed to measure " + name)
        yield name, vtk_to_numpy(data).copy()


def center_scaled_jacobian(points, cells):
    """Evaluate the three derivatives of the trilinear mapping at the centre."""
    y = points[cells]
    pairs = (
        ([1, 2, 5, 6], [0, 3, 4, 7]),
        ([2, 3, 6, 7], [0, 1, 4, 5]),
        ([4, 5, 6, 7], [0, 1, 2, 3]),
    )
    u, v, w = [(y[:, p] - y[:, q]).mean(1) for p, q in pairs]
    product = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1)
    if np.any(product <= 0.0):
        raise ValueError("Singular centre derivatives")
    return np.einsum("ij,ij->i", np.cross(u, v), w) / product


def measure(v, c, audit, *, batch_size=200_000):
    """Compute independent VTK/Verdict metrics and check the native measurements."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive batch size")
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or not len(c)
        or c.shape != (len(c), 8)
        or c.dtype.kind not in "iu"
        or c.min() < 0
        or c.max() >= len(v)
    ):
        raise ValueError("Invalid Hex8 geometry")
    if audit.shape != (len(c), 5) or not np.isfinite(audit).all() or np.min(audit) <= 0:
        raise ValueError("A positive, finite Hex8 certificate is required")
    xyz = np.ascontiguousarray(v, dtype=np.float64)
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(xyz, deep=False))
    out = np.empty((len(RULES), len(c)), dtype=np.float64)
    out[0] = audit[:, 4]
    # Compute the full max/min over all 12 edges. vtkMeshQuality 9.2 can
    # underestimate this ratio when the longest edge joins opposite faces.
    out[2] = audit[:, 2]
    fields = [r.field for r in RULES[1:10] if r.field != "EdgeRatio"]
    for lo in range(0, len(c), batch_size):
        sel = slice(lo, lo + batch_size)
        h = c[sel]
        for name, row in _measure(points, h, fields, "Hex"):
            i = next(j for j, r in enumerate(RULES) if r.field == name)
            if i == 1:
                # Verdict includes the centre in addition to all eight corners.
                ref = np.minimum(audit[sel, 0], center_scaled_jacobian(xyz, h))
                if not np.allclose(row, ref, rtol=1.0e-9, atol=1.0e-10):
                    raise ValueError(f"VTK and native {name} disagree by {max(abs(row - ref))}")
            out[i, sel] = row
        quads = h[:, FACES].reshape(-1, 4)
        for i, (_, row) in enumerate(
            _measure(points, quads, [r.field for r in RULES[10:]], "Quad"), 10
        ):
            op = np.max if RULES[i].op == "<=" else np.min
            out[i, sel] = op(row.reshape(-1, 6), axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite quality value")
    return out


def evaluate(values, levels):
    """Return per-cell failure bit masks and statistics, without rounding at limits."""
    if values.shape != (len(RULES), len(levels)) or not np.isfinite(values).all():
        raise ValueError("Invalid quality matrix")
    core = levels == 0
    if not np.any(core):
        raise ValueError("An FSI audit requires core elements")
    masks = {k: np.zeros(len(levels), np.uint16) for k in ("general", "fsi")}
    table = {}
    for bit, (r, x) in enumerate(zip(RULES, values)):
        test = {">": np.greater, ">=": np.greater_equal, "<=": np.less_equal}[r.op]
        rec = {"bit": bit, "comparison": r.op, "all": summary(x)}
        for key, flags in masks.items():
            limit = getattr(r, key)
            excluded = key == "fsi" and r.core_only
            failed = ~test(x, limit)
            if excluded:
                failed &= core
            flags[failed] |= np.uint16(1 << bit)
            count = int(core.sum()) if excluded else len(x)
            n = int(failed.sum())
            rec[key] = dict(
                limit=limit,
                n=count,
                failed=n,
                pass_pct=100 * (1.0 - n / count),
                core_failed=int(np.count_nonzero(failed & core)),
            )
        region = x[core] if r.core_only else x
        i = int(region.argmax() if r.op == "<=" else region.argmin())
        rec["worst"] = float(region[i])
        rec["worst_cell"] = int(np.flatnonzero(core)[i]) if r.core_only else i
        rec["fsi_scope"] = "core" if r.core_only else "all"
        table[r.field] = rec
    report = {"metrics": table, "counts": {}}
    for key, flags in masks.items():
        groups = {}
        for group, sel in (("all", slice(None)), ("core", core), ("layers", ~core)):
            subset = flags[sel]
            bad = int(np.count_nonzero(subset))
            groups[group] = dict(
                n=len(subset),
                failed=bad,
                pass_pct=100 * (1.0 - bad / len(subset)) if len(subset) else None,
            )
        report["counts"][key] = groups
    report["fsi_pass"] = not bool(masks["fsi"].any())
    return report, masks
