# MESH-49: reference common-refinement conservative projection

A bounded serial reference implementation for one material domain of
two valid nonoverlapping Tet4 meshes covering the same reference volume.
Reuse MOPT-33's deterministic AABB tree and existing normalized halfspace
intersection hull. P1 extends the existing shared hull into subtetrahedra
from its center, checking each piece sum against the overlap map. Coverage of every source and target cell
must close independently; unmatched volume is rejected.

For P0, each target cell receives overlap-weighted averages. For P1,
assemble the consistent target mass matrix and exact source/target
affine-product integrals on intersection pieces. Solve M_target u=b.
The constant test function establishes componentwise conservation.
Independent before/after integral, range, coverage and linear-residual
checks are recorded; no global multiplicative correction is applied.

```bash
eonmesh project-field source target source.vtu --settings projection.json --field-name u --domain fluid -o projected
```
Example projection.json: {"degree":1,"max_pair_checks":2000000}.
Use degree=0 for cell data. FSI meshes require explicitly separate
fluid/solid domain selection. A coordinate displacement can recover
the source reference coordinates from VTU. Output is reference VTU and
source-linked projection receipt, not a native restart. No anatomical
subregion projection, extrapolation or positivity limiter. P1 L2 may
overshoot source bounds; record both ranges. Input meshes must be valid
non-overlapping conforming triangulations; topology checks and mutual
coverage are not a proof of arbitrary self-intersection absence.
Floating-point plane/hull tolerances inherit MOPT-33's conditioning and
coverage checks. This is bounded serial BVH search and sparse mass
assembly, not distributed field transfer or a scalability claim. Current
configuration ALE mass/momentum, nonlinear energy, incompressibility,
interface continuity across separately projected traces and time
histories require separate constrained projections and qualification.
