# MESH-52: current ALE divergence-constrained velocity projection

Stacked on MESH-51. This is a bounded serial P1 velocity reference solver,
not a replacement for the EONSim stabilized mixed discretization or a
native checkpoint writer.

At the same accepted time, both fluid meshes must have unchanged oriented
reference/current exterior traces and positive deformation Jacobians.
As in MESH-51, all exterior velocity nodes are prescribed exactly.
Use current geometry for every volume integral and gradient.

Minimize the current L2 distance to the source velocity over continuous
target P1 nodal velocities, subject to three current momentum integrals
and one of two divergence constraints:

- weak_p1 (default): every continuous P1 pressure hat function has zero
  integral against spatial divergence. This does NOT imply cellwise zero
  divergence or compatibility with a particular stabilized CFD residual.
- cellwise_p0: the constant spatial divergence of every target Tet4 is
  zero. This stronger constraint may lock the continuous P1 space.

The current cross-mass and consistent mass come from the established P1
kernel. A single velocity normalization preserves the coupled Euclidean
objective. Pressure rows are normalized by their own lumped pressure
measure, and divergence is nondimensionalized by the cube root of target
current volume. Prescribed values are eliminated; the free velocity mass
is factored and a rank-revealing dense Schur system solves the remaining
constraints. Rank deficiency is allowed, infeasibility is not. Every
original constraint and every free KKT row is checked after rescaling.
No constraint is silently softened. Constraint row scaling only downscales large free rows; it never amplifies cancellation-level weak pressure rows into spurious constraints. Physical mass and each momentum
component are checked using current volumes and constant density; energy
change and actual cell divergence are diagnostic.

Python array API (same first seven arguments as MESH-51):

```python
from eonmesh.divergence_projection import project, verify
cfg = {"density": 1060.0, "divergence_mode": "weak_p1"}
u, multipliers, report = project(X, x, t, Y, y, s, source_velocity, cfg)
checked = verify(X, x, t, Y, y, s, source_velocity, u, multipliers, cfg)
```

Verification rebuilds the overlap and checks the original equality
constraints and KKT stationarity without refactorization or rerunning
the global velocity solve. It shares the mass/intersection assembly
and does not constitute an independent geometric proof. This stage
has an array API only; archive/CLI integration belongs to the subsequent
multi-field FSI workflow.

The explicit reference caps are 3000 free velocity DOFs, 512 constraint
rows and 1.5 million dense Schur-right-hand-side entries. The default
dimensionless constraint tolerance is 1e-9 (accepted range 1e-12 to 1e-8).
A separate production sparse/matrix-free solver will be necessary for
large meshes. No pressure transfer, temporal incompressibility, variable
density, moving boundary remap, solver stabilization or FSI history/restart
qualification is claimed.
