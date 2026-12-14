# MESH-58F3D: optional compressed Newton history solve

Implement MESH-58F3C's historical rate-space compression in the actual
bounded fixed-geometry Newton solve. Set compress_history=True on
solve_history. The original uncompressed path remains the default.
Compress only previous/older normalized coordinates using Q, the
orthonormal retained right singular basis of [beta Z1, gamma Z2].
Handle a zero-column history map explicitly. Check Q orthogonality
and rate-map reconstruction before solving. Keep the endpoint velocity
and all pressure coordinates. Lift every trial into all three physical
layers before recomputing BDF2 rates and physical residuals.

The initial residual-family scale is computed using the original full
Jacobian. Subsequent compressed Jacobians directly use T H Q for the
history columns, rather than assembling and multiplying the full global
Jacobian by a dense projector. Use the same original column count in
the numerical rank cutoff. The final correction norm is also audited
after lifting. All original integral, trace, radius and physical
residual gates are unchanged. No candidate is returned on failure.

Three new and nine inherited isolated tests passed. The new tests
compare nontrivial compressed/uncompressed solves, handle a zero-column
rate map, and check rejection controls. On the SHA-256 authenticated
raw-HDF5 archive 16716964797, reused the independently reconstructed
three-layer dual-measure baseline and ran five paired algebraic solves
in single-thread BLAS (NumPy 2.3.5, SciPy 1.17.0). No physical solver
was run.

| Quantity | Original | Compressed |
| --- | ---: | ---: |
| Variables | 212 | 167 |
| Rank | 148 | 148 |
| Newton updates | 2 | 2 |
| Max pure momentum row | 1.402729e-17 | 1.185888e-17 |
| Max pressure row | 6.993104e-18 | 8.782038e-18 |
| Independent quadrature momentum max | 2.428613e-17 | 2.144010e-17 |
| Independent quadrature pressure max | 8.199279e-18 | 9.039536e-18 |
| Max dual-measure integral relative error | 1.318913e-16 | 3.332466e-16 |
| Lifted correction norm | 0.002990774156444 | 0.002990774156445 |
| Median solve seconds (5 runs) | 0.232229 | 0.237397 |

Maximum candidate field difference 7.980e-17; velocity-rate difference
(including all returned physical columns) 2.274e-13. Fixed trace and
trace rates were identical. Insufficient correction radius 1e-10
was rejected by the compressed path. A 21.2% reduction in unknowns
does not establish a performance benefit: this small case's overall
median solve time is slightly higher, including the compression
construction and unchanged physical tangent work. Keep it optional.
No large-scale speed or memory benefit is claimed.

The existing archive workflow now runs --rank-audit --compressed-audit,
using the already reconstructed baseline for both algebraic paths.
It independently checks compressed quadrature, BDF2 rates, signed
integrals and original/candidate equivalence, preserving the canonical
uncompressed history sidecar. Integrated repository CI is pending.

    python -m tests.verify_fluid_history_feasibility_archive accepted.zip evidence/fluid-feasibility --rank-audit --compressed-audit

Scope remains bounded pure-fluid fixed-geometry feasibility. No
shared solid/ALE residual, full FSI Jacobian, native restart or
strict-current continuation is qualified. Original archive files
and accepted physical solves are unchanged.
