# MESH-28/29/31: nested reference transfer and synchronized interface refinement

Refinement defaults to edge_policy="interior". Use "interface" to select
only internal fluid-solid interface edges or "both" to permit both types.
All physical exterior edges (including interface rims) remain locked.
For an interface edge, select the entire star in both materials, assign
one common midpoint, and bisect all incident tetrahedra. The verifier
independently reconstructs both child faces and checks exact ownership,
labels, material volumes, positive Jacobians, region topology and
opposite-winding FSI traces. No arbitrary geometry motion or coarsening.

transfer-history accepts only a verified nested edge-refinement receipt.
Existing P1 nodal values are copied; each midpoint receives the mean of
its two parent nodes. P0 cell fields copy their exact parent values.
This reproduces the old finite-element functions and conserves their
reference-volume integrals separately on each domain/component. It is
not arbitrary nonnested remapping or current-configuration ALE mass,
momentum, energy or incompressibility preservation. Fluid/solid values
remain separate, including distinct traces at shared nodes.

A version-1 JSON history spec contains ordered levels with explicit time
and domains, and optional coordinate_tolerance_m. Each domain has path
(relative to spec), point_fields, cell_fields, optional
coordinate_displacement (subtract it to recover reference coordinates).
Use domains fluid and solid for FSI, all for single-region meshes.
Every input must contain exactly the source Tet4 topology, possibly
renumbered, with one-to-one reference coordinates. The field schema and
strictly increasing times are verified across levels. Output reference
VTUs and history.json include source/target and input/output hashes and
componentwise integral receipts. No restart writer or temporal integrator
state inference; EONSim checkpoint format and ALE state compatibility
must be developed and validated separately.

The physical workflow reuses the completed coarse FSI endpoint and step-3
VTUs from its existing indicator test. It selects interface-adjacent
cells using the observed spatial indicator, transfers two accepted time
levels (including exported algorithmic acceleration and mesh velocity
fields), checks reference integrals and shared kinematic traces, then
solves the new mesh from initial conditions. This is not a generalized-alpha
restart qualification. The independently recorded interface indicator may
increase or decrease; do not infer a guaranteed error reduction.
