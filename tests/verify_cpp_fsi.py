"""End-to-end CPP-26..35 check on the repository's stenotic two-material tube."""
import json
from pathlib import Path
import numpy as np
from eonmesh import native
from eonmesh.conservative_transfer import nested_geometry, prolong, restrict
from eonmesh.domains import interface_pairs, label_faces, split
from eonmesh.quality import analyze
from eonmesh.tube import generate


def run():
    recipe = Path(__file__).resolve().parents[1]/"examples"/"tube-fsi.json"
    cfg = json.loads(recipe.read_text())
    p, t, r, boundary = generate(cfg["geometry"], .001)
    a = analyze(p, t, r)
    old = split(p, t, r, a, label_faces(a, boundary))
    initial = len(interface_pairs(*old))
    m = np.broadcast_to(np.diag([2e6, 3e6, 3e6]), (len(p), 3, 3))
    result = native.refine_metric(p, t, r, m, edge_policy="interface", max_edges=64,
                                  min_quality=cfg["quality"]["min_mean_ratio"])
    x, c, s, parent = [result[k] for k in ("points", "cells", "regions", "parent")]
    if len(result["edges"]) != 64:
        raise AssertionError("not enough accepted interface splits")
    b = analyze(x, c, s)
    # Exterior face IDs and physical tags must survive without relabelling.
    fluid, solid = split(x, c, s, b, label_faces(b, boundary))
    pairs = interface_pairs(fluid, solid)
    np.testing.assert_array_equal(pairs, interface_pairs(fluid, solid, backend="native"))
    if len(pairs) != initial+64:
        raise AssertionError("missing shared node")
    v, w = nested_geometry(p, t, r, x, c, s, parent)
    point = native.nested_p1(p, t, r, x, c, s, parent, p)
    np.testing.assert_allclose(point, x, atol=1e-15, rtol=0)
    field = np.column_stack([np.sin(np.arange(len(t))), np.where(r == 10, 1., -2.)])
    child = prolong(field, parent, v, w, backend="native")
    back = restrict(child, parent, v, w, backend="native")
    np.testing.assert_allclose(back, field, rtol=2e-12, atol=1e-14)
    integral = {}
    for tag in (10, 20):
        before = v[r == tag] @ field[r == tag]
        after = w[s == tag] @ child[s == tag]
        scale = v[r == tag] @ np.abs(field[r == tag])
        error = float(np.max(np.abs(after-before)/scale))
        if not np.isfinite(error) or error > 2e-12:
            raise AssertionError("regional conservation failure")
        integral[str(tag)] = error
    face = fluid.faces[fluid.tags == 3]
    centroid = fluid.points[face].mean(axis=1)
    traction = np.column_stack([np.ones(len(face)), 4*centroid[:,0], -3*centroid[:,1]])
    force = native.interface_loads(fluid, solid, traction)
    np.testing.assert_array_equal(force["pairs"], pairs)
    return dict(input_cells=len(t), output_cells=len(c), pairs_before=initial,
                pairs_after=len(pairs), splits=len(result["edges"]),
                p1_max_error_m=float(np.max(np.abs(point-x))),
                p0_regional_relative_error=integral,
                force_error_N=force["force_error"], moment_error_Nm=force["moment_error"])


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
