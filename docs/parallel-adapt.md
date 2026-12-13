# MESH-23/24/25: parallel rank-file output and conservative adaptive refinement

```bash
eonmesh partition source --parts 8 --workers 4 -o shards
eonmesh estimate source solution.vtu --field-name u --rhs -6 --theta 0.5 -o marks.json
eonmesh transform source --method refine --marking marks.json -o derived
eonmesh transform-check source derived
eonmesh transform source --method flips -o repaired
```

Partition export uses independent rank-file writers with bounded threads,
followed by the same full serial semantic readback. This is not parallel
HDF5 or MPI-IO. All-or-nothing directory publication remains.

For scalar constant-k Poisson on a pure single-domain Tet4 mesh with all
Dirichlet boundaries, estimate computes cell residual h^2 f^2 V/k plus
half of each interior flux-jump contribution h_F |F| jump^2/k. Input
requires one finite P1 nodal value per exact source coordinate, and
a user-supplied constant RHS. Dörfler marking selects a minimal sorted
prefix of squared indicators reaching theta of the total. This is an
indicator, not a guaranteed error bound or a CFD/FSI estimator.

The refinement coordinator chooses a longest eligible non-protected edge
for each marked cell, finds its complete tetrahedron star (including
other ownership partitions), and reserves disjoint cell stars. Parallel
workers test child volumes and quality; one global midpoint per accepted
edge makes every incident face conforming. No exterior/material-face
refinement, hanging nodes, coordinate movement or automatic lowering
of quality. Source meshes with anatomical labels or mixed element
metadata are rejected rather than silently losing those fields.
The first implementation is shared-memory, global connectivity and
limited to one million input cells. Distributed memory, MPI cavity
exchange and dynamic load balancing remain unimplemented.

The derived directory contains mesh.npz, recipe.json, mesh/ (ordinary
EONSim-compatible Tet4 bundle) and transform.json. Transform-check
validates hashes, exact protected faces, material volumes, quality and
replays selected cavity operations against the original cells without
rerunning the meshing or candidate search. The explicit tet_mesh import
format is zero-based NPZ format=1, points in recipe units, cells,
regions (10/20), exterior_faces and exterior_tags.

## Transitional MPI evaluation

```bash
mpiexec -n 4 python -m eonmesh.mpi_refine source --marking marks.json --settings refine.json -o derived
``

Install mpi4py matching the MPI runtime. Rank zero selects complete edge
stars, then scatters compact local geometry tasks to workers and gathers
ordered decisions. The normal transform checker replays the accepted
operations and publishes one global conforming result. The new CI compares
actual two-rank output with serial connectivity and labels exactly. No rank
writes a partial shared mesh. The global source, candidate selection and
publication still reside on rank zero; this is not a fully distributed
mesh generator, dynamic load balancer, or MPI-IO implementation.

A separate CI benchmark measures actual 1,053,696-cell sharded VTU writes
with one and four workers, plus complete semantic readback. It excludes
mesh construction and global layout from write timing. It does not imply
parallel native HDF5 or throughput on a specific shared filesystem.

## Experimental steady Stokes marking

`eonmesh estimate-stokes source solution.vtu --viscosity 1 --force 0 0 0 --theta 0.6 -o stokes-marks.json`

The steady constant-viscosity P1/P1 indicator contains element momentum
residual h^2 |f-grad p|^2/mu, incompressibility mu |div u|^2, and interior
viscous stress jumps. It assumes all velocity Dirichlet boundaries and
continuous P1 pressure. It omits stabilization consistency terms, Neumann
residuals, nonlinear convection, temporal error and FSI interface/solid
error. It is explicitly exploratory, not a certified estimator; the
actual Stokes campaign records before/after solution error, even if worse.

For the pinned EONSim legacy manufactured Stokes channel, the test driver
makes a separate solver-only six-plane boundary-tag file and verifies
identical nodes, cells and exterior faces after readback. The original
EONMesh bundle keeps its inlet/outlet/wall roles. The z planes have
natural tangential symmetry conditions in the legacy solver, so the
Stokes indicator comparison deliberately omits boundary residual terms
and is exploratory, not a certified all-Dirichlet estimator test.

## Convergence qualification

The original three-level Stokes experiment exposed a pre-asymptotic
n=2-to-4 L2 order of 1.1811 (below 1.2). Keep that failure visible and add
an n=16 solve. The four-level campaign requires every error to decrease
and both finer refinement pairs to exceed the original 1.2 threshold.
This qualifies the finer range only, not the original coarse pair; the
coarse result and its failed gate remain in the convergence receipt.
The Poisson three-level thresholds are unchanged. Store and print the
convergence receipt before adaptive re-solves, so a later failure cannot
hide already completed numerical results.
