# CORE-05–12 — mesh geometry foundation and acceptance gaps

This branch extends CORE-02–04, without adding physical equations, material
constitutive solvers, time integrators, or FSI Newton corrections.

| Stage | Delivered in this branch or prerequisite | Still required for full stage qualification |
| --- | --- | --- |
| CORE-05 | Discrete tagged triangular surface seams, sharp edges and corner/feature vertices | Connect feature constraints to OCC surface projection and general surface remeshing; prove CAD/trim fidelity |
| CORE-06 | Complete oriented Wedge6 layer columns; verify straightness, relative growth and generated thickness | Robust layer generation on curved branches, variable thickness, collision-aware local layer termination |
| CORE-07 | Pyramid5 reduced Jacobian and integrated-volume audit | Conforming Tet/Prism/Pyramid/Hex generation, mixed face incidence and solver exchange |
| CORE-08 | Tet10 cubic determinant Bernstein gate with positive/failed/unresolved classification | Curved-node generation/projection, subdivision of unresolved cells, high-order mixed and curved geometry IO |
| CORE-09 | Deterministic cavity conflict coloring on supplied global IDs across owner ranks | MPI proposal exchange, ownership, atomic cavity commit, ghost updates, rollback |
| CORE-10 | Bounded blocks for Tet4 angles, Pyramid5 and Tet10 Jacobians; existing mesh-size guards | Measured million/ten-million-cell wall time, memory and distributed scalability |
| CORE-11 | Angular quality by physical region, anatomy and their intersection | Real patient-derived meshes, complex branch/tear/wall geometry and anatomical qualification |
| CORE-12 | Verified-bundle CLI angular report and on-demand workbench quality report/export | Full interactive editing, robust mixed/high-order viewing, project/session management and release acceptance |

## New array APIs

- `surface_features.classify(points, faces, tags)`: open edges, tag
  seams, sharp normal changes, protected nodes and corners. It checks
  local orientation/incidence; it is not an OCC feature-curve oracle.
- `layer_columns.reconstruct_columns(wedges, npoints, layers)` returns
  wall-to-core point IDs. `audit_columns` checks prescribed straight
  growth and optional thickness. Generation checks absolute thickness
  in recipe units. Native prism readback independently checks relative
  spacing in SI units. Existing Jacobian/collision gates remain in force.
- `pyramid_quality.pyramid5_metrics(points, cells)`: explicit cyclic
  base corners and apex. Factor the collapsed-coordinate (1-t)^2
  singularity. The remaining determinant is bilinear in base coordinates,
  so its extrema occur at the corners. The reduced scaled minimum is
  dimensionless, volume is in coordinate units cubed. This is not a
  conforming hybrid-mesh generator.
- `tet10_quality.jacobian_audit(points, cells)`: explicit four corner
  nodes followed by EDGE_ORDER. The determinant is cubic; positivity of
  every scaled Bernstein coefficient above a numerical floor suffices
  in exact arithmetic. A negative sampled determinant fails, and an
  inconclusive bound is never counted as positive. The floating-point
  gate is not interval arithmetic or a file-format conversion.
- `cavity_schedule.schedule(footprints, priority=..., owners=...)`:
  every footprint uses globally unique vertex IDs and must include all
  read/write geometry. Each round has no shared footprint vertex. This
  is a serial planning API, not an MPI implementation; every operation
  must be revalidated when executed.
- `angular_quality.report`: minimum/maximum angle, minimum and P05
  margin, bad-cell counts and deterministic original zero-based
  cell IDs by region and anatomy. Angle margin measures distance from
  both 0 and 180 degrees. It is not a medical or solver-quality conclusion.

## Workbench and CLI

    eonmesh angle-check out/mesh --threshold 15 --limit 10

The CLI validates the input bundle and uses its pure Tet4 companion for
hybrid bundles, identifying that choice in the receipt. The GUI computes
quality on demand for pure Tet4 results and binds the report to the
current mesh identity and threshold; mixed users are directed to the
companion CLI. Report export is JSON. No edits to the original bundle.

Ten regression tests exercise feature seams/folds, layer chains,
Pyramid5 volume and inverted mapping, Tet10 affine/curved/invalid and
unresolved classification, cross-rank cavity conflicts, anatomy quality
and CLI readback. No test result is claimed before CI completes.
