# MESH-58F3C: history-rate redundancy and local constraint ranks

For the fixed-geometry fluid endpoint feasibility problem, let Z0,
Z1 and Z2 map normalized endpoint, previous and older velocity
coordinates into the physical fixed-trace dual-measure nullspaces.
The previous and older corrections affect the endpoint residual
only through the BDF2 rate map H=[beta Z1, gamma Z2]. An orthonormal
row-space basis Q of H can replace the two history coordinate groups
by Q times fewer coordinates. This removes the numerical kernel of
H without changing its row Gram matrix or the minimum-norm lifted
Newton increment in retained directions.

The new diagnostic reconstructs the scaled tangent at both the
baseline and accepted feasibility solution with the same initial
scaling. It compares full, history-compressed and endpoint-only
Jacobians; records rank sensitivity at 0.1, 1, 10 and 100 times
the rank threshold; checks the pressure constant-test left-null
action; compares the Gram products and lifted least-squares steps;
and checks the stored solution correction in normalized coordinates.
This is an audit, not a change to solve_history or its acceptance
thresholds. The remaining right nullspace is not removed.

Local isolated replay of the authenticated artifact 16716964797
reused the raw HDF5 history and the MESH-58F3B reconstruction. Four
new plus five inherited unit tests passed. NumPy/SciPy local results:

| Baseline tangent | Full | Compressed | Endpoint only |
| --- | ---: | ---: | ---: |
| Rows | 149 | 149 | 149 |
| Variables | 212 | 167 | 116 |
| Rank | 148 | 148 | 116 |
| Left nullity | 1 | 1 | 33 |
| Right nullity | 64 | 19 | 0 |
| Retained condition | 3494.127 | 3494.127 | 229.856 |
| Scaled unresolved linearized norm | 6.220e-16 | 6.219e-16 | 3.430e-5 |

The historical rate map has 204 physical rate entries and 96
normalized coordinates, rank 51 and nullity 45. Its reconstruction
error is 5.549e-14 in absolute Frobenius norm. The full/compressed
rank 148 is stable over the tested cutoff range at both states.
The baseline scaled residual L2 is 1.106e-4. Historical compression
preserves the row Gram matrix to 5.667e-16 relative and the lifted
Newton step to 9.033e-14 relative. The accepted solution correction
norm is 0.002990774, with an invisible history component norm
2.425e-17. The normalized pressure constant left action is below
1.81e-17 relative. This is numerical local rank evidence, not a
global endpoint-only nonlinear infeasibility or uniqueness proof.

The current archive workflow adds --rank-audit and checks these
pinned ranks and invariants using the same already reconstructed
baseline and solution. It does not launch a second history projection
or repeat a physical solver case. Full integrated CI is pending.

    python -m tests.verify_fluid_history_feasibility_archive accepted.zip evidence/fluid-feasibility --rank-audit

The 21.2 percent reduction in columns is a demonstrated algebraic
compression opportunity, not a measured production speedup. The
actual solver still uses its original variables. A subsequent stage
may implement compressed Newton/SQP solves, with uncompressed
readback, original integral and residual acceptance gates retained.
Shared solid/ALE residuals and physical continuation are unqualified.
