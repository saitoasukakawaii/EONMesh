# MESH-58F3B: bounded nonlinear fluid history feasibility

This serial diagnostic constructs a fixed-geometry fluid solution with
both physical momentum measures preserved on all three BDF2 layers.
It uses the MESH-58F2E dual-measure candidate and the MESH-58F3A analytic
CSR partials. Require the authentic baseline to pass the original signed
integral gates; do not manufacture missing histories. Hold the complete
fluid trace velocity, geometry at every layer, old pressures and natural
traction fixed. Correct only interior fluid velocities on the three
layers and all endpoint pressure nodes. A pressure mean constraint is
intentionally NOT imposed: natural traction makes the pressure constant
observable in the pure fluid momentum rows.

Each layer uses the SVD nullspace of its two normalized measure rows
on interior nodes. This eliminates six scalar equalities per rank-2
layer without squaring the measure condition number. Apply the
variable-step BDF2 coefficients to the velocity-rate Jacobian, and
combine with the endpoint velocity/pressure blocks. The nonlinear
residual is all pure-fluid free momentum components and all PSPG
pressure rows. Use scaled minimum-norm Newton increments in the
retained singular space, fixed residual-family scales, and at most
16 dyadic backtracking trials per iteration. Accept only a decrease
in the scaled residual norm within the normalized L2 correction
radius (default 0.02); the maximum iteration count is 8 by default.
Final acceptance rechecks the original signed integrals and original
physical residuals (max absolute row <= 1e-12). This is feasibility,
not a global optimum or production-scalable nonlinear solver.
Bounded to 256 nodes and 512 cells. No unqualified iterate is returned.

Five isolated unit tests passed, covering compatible rank-one measure
rows, nontrivial nonlinear correction, inadequate radius, unqualified
baseline, invalid controls, and preservation of input arrays. The
local replay of the authenticated artifact 16716964797 used raw HDF5
source history, the independently reconstructed oldest layer, and
the prior dual-measure candidate. 68 pressure nodes, 50 fixed boundary
velocity nodes, 18 free history velocity nodes, 27 pure-fluid free
momentum nodes. The scaled Jacobian has 149 rows and 212 columns,
rank 148. The single redundant row is consistent with the pressure
constant test; no row is omitted from final acceptance.

| Newton iteration | Maximum pure free momentum | Maximum pressure row | Rank |
| --- | ---: | ---: | ---: |
| 0 | 2.779700e-5 | 2.566307e-16 | 148 |
| 1 | 6.108398e-12 | 9.265781e-13 | 148 |
| 2 | 1.402729e-17 | 6.993104e-18 | 148 |

Both updates accepted full steps. Normalized correction norm was
0.002990774, less than 0.02. Maximum changes from the dual baseline
were 5.513647e-6, 4.928327e-6 and 6.922240e-8 in the three velocities,
and 1.324762e-4 in endpoint pressure. Maximum dual signed relative
integral error was 1.319e-16. Fixed trace rates and mesh velocity
were exactly unchanged. The intentionally inadequate radius 1e-10
was rejected. Independent degree-two tetrahedral quadrature, using
a separately evaluated BDF2 difference formula and outward face
normals, yielded residual maxima 2.428613e-17 and 8.199279e-18.
Independent velocity-rate difference was 7.772e-16.

The integrated archive CI calls the production native reader and
history projection, independently checks original integrals and
quadrature rows, and writes a separate digest-bound diagnostic
history. Full repository CI is pending.

    python -m tests.verify_fluid_history_feasibility_archive accepted.zip evidence/fluid-feasibility

No shared structural momentum, solid stress, ALE equilibrium, complete
reduced Jacobian, global nonlinear optimality, native restart or
strict-current physical continuation is established. Earlier
accepted physical solves and source archives are not rerun or changed.
