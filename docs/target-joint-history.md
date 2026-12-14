# MESH-58F2C: three-layer current momentum and endpoint pressure

This diagnostic candidate combines three independent minimum-current-mass
velocity corrections with the endpoint pressure-only correction from
MESH-58F2B. It is a blockwise feasible construction, not a global joint
minimum over pressure, velocity and geometry.

At each actual history layer, hold geometry and all fluid boundary
velocities fixed. Given authenticated signed current source momentum
per unit density I and consistent target mass M, solve

    min 1/2 delta_u^T M delta_u
    subject to lump(M)^T delta_u = I - integral(u),
               delta_u = 0 on the complete fluid trace.

Use a normalized consistent mass matrix, one sparse principal-minor
factorization and a scalar Schur complement shared by the three velocity
components. Audit the actual stored velocity and the KKT stationarity.
Reject incompatible fixed-trace momentum. The absolute momentum error
limit is 5e-10 times the source component absolute integral plus the
shared 64-epsilon roundoff floor. Recompute BDF2 endpoint rates using
all three corrected layers, then solve the fixed-tau uncondensed pressure
equation. Never relax flux compatibility or modify the pressure RHS.

Four new isolated unit tests passed. The local raw-HDF5 replay reused
the SHA-256 authenticated archive 16716964797 and the independently
reconstructed oldest reference layer from MESH-58F2A/B. The two-rank
source ownership and both original target snapshots were checked.
With NumPy 2.3.5 / SciPy 1.17.0, all 216 fluid cells and 68 nodes were
retained, including 50 fixed trace nodes.

| Layer | Before momentum relative error | After momentum relative error | Max velocity correction |
| --- | ---: | ---: | ---: |
| Endpoint | 7.179579e-10 | 5.275572e-16 | 2.251261e-12 |
| Previous | 3.990912e-10 | 3.332442e-16 | 8.091199e-13 |
| Older | 9.561463e-11 | 1.409235e-15 | 4.607423e-14 |

The independent dense velocity KKT reproduced the three corrected
velocity arrays to binary64 precision. All trace velocities and
endpoint fluid/ALE trace rates stayed exact. The final endpoint
pressure row maximum was 2.625396e-16; independent dense pressure
difference was 1.787633e-15 and independent full residual 2.619432e-16.

The current-momentum correction does not additionally enforce the
reference integral. Maximum absolute reference integral changes
in the local replay were 6.630323e-12, 2.382989e-12 and 1.356961e-13
respectively; the archive report retains these diagnostics rather than
claiming exact conservation in both measures. The older layers,
including the previously accepted target velocity fields, are changed
only in a separate diagnostic candidate, never in the original archive.

    python -m tests.verify_joint_history_archive accepted.zip evidence/joint-history

The new CI exercises the production native-reader/history transfer
and sparse correction against independently assembled dense KKT
oracles. It writes digest-bound sidecars without changing solver
restart format. Full repository CI remains required. No prescribed
pressure trace, dynamic stabilization, current solid remap, complete
FSI residual or strict-current physical continuation is qualified.
No previously validated physical solver case was repeated.
