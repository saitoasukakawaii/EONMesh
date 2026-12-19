# EONMesh architecture and development boundary

EONMesh is the geometry, mesh and field-transfer component of EON.
EONSim-new owns physical finite-element equations and time integration.

[Tet4 architecture review and native SPR](native-spr.md) covers module dependencies,
the portable C++ target, and independent verification of optimization stages.

## In scope for EONMesh

- CAD / surface preparation and volumetric meshing, labels, boundary
  layers, high-order and mixed-element geometry.
- Mesh quality, topological changes, geometric smoothing, geometric
  or metric PDE optimization, adaptive refinement/coarsening, and
  partitioning/parallel mesh management.
- Mesh-derived estimators and solver-supplied indicators, reference
  geometry, conforming interface identity, field interpolation and
  conservative projection, data formats and verifiable handoff.
- Independent read-only geometric and physical handoff checks using
  pinned evidence, without claiming solver ownership.

## Solver-side responsibilities

Physical fluid/solid constitutive models, time integration, ALE
equations in a coupled physical solve, fluid/solid residuals and
Jacobians, Newton/Krylov and preconditioning, shared-row equilibrium,
and physical correction of a restart state belong to EONSim-new.
Mesh-side geometric optimizers and algebraic conservative field
projection are distinct from solving the coupled physical equations.

The solver can consume a mesh candidate and mapped histories, enforce
its own discrete equations and constraints, then supply acceptance
receipts and indicators back to EONMesh. A field-transfer receipt alone
does not certify a physically admissible restart.

## Existing historical evidence

MESH-58 fluid/solid residual reconstructions, tangent and feasibility
experiments already in the repository are retained for reproducibility;
no destructive removal or unreviewed cross-repository migration is
performed. Their production solver responsibilities must be reviewed
for migration to EONSim or retention as independent validation-only
tools. Do not extend those experiments into a duplicate physical solver
inside EONMesh. The [PR #71 recovery experiment](solid-endpoint-feasibility.md)
is confined to the test suite for manufactured perturbations of archived
checkpoints. It is excluded from the installed package and mesh workflows.

New development focuses on mesh-core topology and quality, robust
geometry, boundary layers and mixed/high-order elements, scalable
parallel meshing/adaptation, medical geometry and field-transfer
contracts. Each geometry PR should identify its mesh-only invariants,
tests and acceptance criteria. Reuse accepted physical evidence rather
than manually repeating unrelated long physical simulations. Existing
CI gates must not be silently bypassed.

See [octahedral flips](octahedral-flips.md) for the first mesh-core
quality improvement after the scope correction.
