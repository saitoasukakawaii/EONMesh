# MOPT-33: conservative continuous P1 projection between nonnested meshes

Requires the existing SciPy extra: pip install ".[dissection]".

    python -m eonmesh.p1_projection SOURCE TARGET nodal.npy -o PROJECTED
    python -m eonmesh.p1_projection SOURCE TARGET nodal.npy -o PROJECTED --check

Both meshes must be verified nonoverlapping conforming Tet4 partitions
of the same physical material domains in the same coordinate frame.
The source NPY contains one continuous P1 nodal value per volume.vtu
point, with optional trailing component dimensions. No extrapolation
outside the source domain is permitted.

The overlap search uses the qualified P0 geometry path. Triangulate
each convex intersection's surface and cone its facets to an interior
point. Integrate the product of source and target barycentric shape
functions exactly on each resulting tetrahedron. This gives the local
cross-mass block C; check both sets of basis-function first moments
against the independent original cell volumes. The consistent target
mass matrix is assembled from actual tetrahedra, never lumped.

For a fresh map, each accepted pair supplies its geometry directly to
the block assembler. It solves for the barycentric coordinates of the
integration pieces in batches and adds the moments in face order. The
search retains 16 doubles per positive pair for these blocks and releases
the hulls as it goes. A caller supplying an existing map still triggers
independent geometric replay of every stored block. Export verifies its
on-disk evidence before publishing the directory. See the
[layer change benchmark](nonnested-remap.md#reproducible-moving-layer-example)
for a repeatable example.

The sparse solve minimizes the L2 error, subject to exact integral
constraints for each material and explicitly prescribed target nodes:

    M_ff u_f + B_f^T lambda = rhs_f - M_fc g
    B_f u_f = required - B_c g

Here B integrates each material (normalized by its measure). The
free SPD mass block is factored once. A small rank-revealing Schur
solve enforces the material constraints simultaneously; dependent or
fully constrained rows must pass all integral checks. Up to 32 material
rows are supported. Infeasible constraints are rejected.

Optional --fixed FILE.npz supplies zero-based target point indices in
nodes and their complete prescribed values in values; no inferred
Dirichlet values. Supply the same file to --check. Source/target mesh
and field/constraint hashes are bound to the output. The evidence
contains cross_mass.npz (positive intersections, 4x4 blocks, first
moments, material labels and Lagrange multipliers), field.npy, and
projection.json. The independent check reconstructs each retained
intersection, first moments, the physical regional integrals and free
KKT stationarity without solving the linear system again.

Tests use exact common-refinement quadrature on a known nonnested
split tetrahedron, affine/constant reproduction, signed fields,
independent constrained dense KKT solutions, shared-node multi-material
constraints, infeasible constraints and tampered output.

This is a serial reference implementation, not a production-scale
distributed solver. The overlap map, sparse factorization and dense
node-by-material Schur work arrays require memory. The meshes must be
valid and nonoverlapping; volume closure alone is not collision proof.
No automatic divergence-free velocity projection, separate discontinuous
fluid/solid traces, pressure gauge treatment, native FSI history or
restart reconstruction is implied. A momentum field is conserved only
if the supplied nodal quantity actually represents that momentum.
P1 L2 projection is not a positivity-preserving limiter.
