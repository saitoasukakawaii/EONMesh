# CORE-04B: graded anisotropic metric input for MMG3D

The existing CORE-04 log-Euclidean graph smoother is now available as an
opt-in part of MMG adaptation. It regularizes the actual nodal tensors
written into the Medit solution file, rather than merely producing a
separate diagnostic array.

Example adaptation options (merge into a valid mesh recipe):

```json
{
  "mode": "anisotropic",
  "metric": [[1, 0, 0], [0, 1.5, 0], [0, 0, 1.5]],
  "preserve_surface": true,
  "gradation": 1.3,
  "metric_gradation": {
    "factor": 1.3,
    "max_log_change": 2.0,
    "max_passes": 200,
    "anchors": "none"
  },
  "quality_guard": {"on_degradation": "rollback"}
}
```

Also supports anisotropic-centerline (its normal tensor controls remain
required). The first integration is limited to all-domain adaptation,
a fixed surface and a quality guard with retained source and candidate
snapshots. Fluid-only adaptation, uniform modes and an unlocked surface
are rejected when the new option is present. Default behavior is unchanged.

* factor bounds the source graph edge Frobenius log-metric jump by
  2 log(factor). This is not a general directional Loewner-order bound.
* max_log_change caps the per-node Frobenius log change from the raw
  tensor; nonconvergence or a violated cap rejects the candidate.
* anchors=boundary fixes the metric tensor at each existing exterior
  and material interface vertex; anchors=none allows all tensors to
  change while the mesh geometry still has a locked surface.
* gradation is the existing independent MMG -hgrad argument; the two
  controls have different meanings.
* The source graph is bounded to 200000 points, cells and unique edges
  (the edge budget is checked after bounded extraction).

The VTU adaptation_metric.vtu retains the actual supplied tensors in
Metric_recipe_units_minus2 and the original recipe tensors in
RawMetric_recipe_units_minus2. The regularized tensors are used directly
by the same Medit writer. adaptation.json records the original and
supplied metric statistics, graph edge and anchor counts, maximum
log-metric jump before and after regularization and maximum log change.

The independent bundle checker reconstructs the original graph from
adaptation_before.vtu and the original tensor field from the recipe,
checks identity, SPD, fixed tensors, log-jump and total change, and
recomputes the receipt from the retained tensor array. It does not rerun
the iterative smoother or MMG. This certifies an admissible supplied
metric, not a uniquely optimal smoothing, nor the achieved gradation of
the output mesh. The existing quality/volume/surface/collision gates
remain unchanged. The metric-check command still evaluates the original
recipe field on cell centroids; it identifies that distinction and
includes the source-graph input receipt.

Five regression methods cover invalid controls, constant anchored
no-op, nonconstant source metric and forged input, actual SOL
serialization with an isolated backend capture, and a real MMG
fixed-boundary bundle roundtrip when dependencies are installed.
No new physical solver, state recovery, or FSI equations are introduced.
