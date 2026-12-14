# MESH-58D: independent stabilized ALE pressure rows

For the pinned EONSim commit 1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4,
the affine P1/P1 Tet4 pressure row in include/eonsim/fluid_residual.hpp
is the sum of the Galerkin continuity moment and a PSPG term:

    R_a = V * (div(u)/4 + tau * grad(N_a) dot mean(R_m))
    mean(R_m) = rho * mean(du/dt)
              + rho * grad(u) * mean(u-w) + grad(p)

Here V and gradients are evaluated on the current mesh, w is the ALE
mesh velocity, and tau is constant on each cell. The P1 strong viscous
Laplacian vanishes inside affine cells with cellwise constant viscosity.
The independent NumPy kernel accepts the explicit nodal time derivative
and ALE velocity, then separately assembles inertia, advection and
pressure-gradient PSPG contributions. BE startup and variable-step BDF2
are reconstructed using the same effective dt and older-state weight
documented in EONSim's include/eonsim/time_integration.hpp. This is
not an implementation of its dynamic tau, generalized-alpha, reduced
RCR rows, or full residual.

The archived verification uses the exact original artifact 16716964797
from run 49212239065 (see evidence/mesh-58b.json). It contains three
complete accepted generations, allowing both BDF2 rates to be computed
from actual older states. Native read audits ownership, clocks,
physical and boundary topology, and the test cross-checks the accepted
history links and solver CSV. No synthetic older state or new physical
solve is used. A successful check requires nonzero Galerkin and PSPG
rows and their combined residual below 1e-10, with a relative
cancellation residual below 1e-9.

Run with the retained byte-identical source ZIP:

    python -m tests.verify_stabilized_continuity_archive accepted.zip report.json

This source-operator qualification explains why enforcing zero weak
divergence alone is inconsistent with the stabilized accepted state.
It does not establish a feasible target transfer, a complete solver
residual audit or a successful strict-current continuation. A later
transfer must account for pressure, ALE velocity and both older
velocity histories; it must not simply freeze or discard the PSPG term.

## MESH-58E: pressure-row joint tangent

For fixed density and cellwise tau, write the element pressure row as

    r_a = V * (tr(G)/4 + tau * g_a dot m)
    G = grad(u), c = mean(u-w)
    m = rho*mean(udot) + rho*G*c + grad(p).

At fixed geometry, the independent velocity, pressure, velocity-rate
and ALE mesh-velocity blocks are assembled as CSR matrices with
node-major vector columns. In particular, the pressure block is
V*tau times the gradient Gram matrix; it is symmetric positive
semidefinite and annihilates a constant pressure.

The exact matrix-free directional action also accounts for moving
geometry. For H=grad(delta x),

    delta V = V*tr(H)
    delta g_a = -H^T*g_a
    delta m = rho*mean(delta udot) + rho*(delta G*c + G*delta c)
              + delta grad(p).

With accepted histories held fixed, BE/BDF2 endpoint perturbations
use delta udot=delta u/effective_dt and
delta w=delta x/effective_dt on this conforming fixed-tau case.
The caller must provide the appropriate chain directions. The
module does not differentiate stabilization parameters, modify
accepted histories, or implement the full FSI Newton Jacobian.

Tests compare all five independent directions and their sum to
centered finite differences on two nonorthogonal tetrahedra,
including convection disabled. They compare sparse block products
to the matrix-free action, exercise pressure-gauge and rigid
translation invariance, and test endpoint derivative chains.
No previously validated physical solver case is repeated.

### Archived tangent qualification

The archive gate now also tests the five independent directions and
the coupled endpoint direction on every accepted generation of the
same SHA-256-pinned source ZIP (216 fluid cells, 68 pressure rows).
Each direction uses a deterministic seeded perturbation and two centered
finite-difference step lengths, 1e-4 and 5e-5. The coupled perturbation
recomputes the perturbed BE/BDF2 rates from the original unchanged
histories, independently of the analytic rate coefficient
1/dt (BE) or 1/dt + 1/(dt + previous_dt) (BDF2).
The four sparse partials are compared against matrix-free actions using
absolute-row-sum error bounds; the pressure gauge is checked separately.
The finite-difference bound combines a 2e-6 relative term and a
roundoff allowance derived from the split residual magnitude.

    python -m tests.verify_stabilized_continuity_archive accepted.zip report.json --jacobian

The report records direction seeds, action magnitudes, both observed
finite-difference errors and bounds, sparse errors and gauge errors.
The check is source-only, uncondensed, fixed tau and does not establish
a target transfer, constrained physical Jacobian, dynamic stabilization
or strict-current FSI continuation. No physical solve is performed.

## MESH-58F2A: authentic third BDF2 reference layer

The pinned MESH-58D archive includes all three accepted source
generations but only the last two projected target layers. Reconstruct
the missing oldest layer from accepted step 1, never by extrapolation.
Require exact previous/current field links for velocity, pressure,
mesh and solid displacement, consecutive accepted clocks, unchanged
physics signature, matching native source geometry and byte-identical
rank-1/rank-2 target snapshot and cross-mass evidence. Preserve the
previously accepted target endpoint and previous layer unchanged.

Reuse the retained reference P1 operator when its actual blocks pass
the current geometry kernel's existing verification tolerance. An
authenticated older operator may differ after MESH-59A3: report the
offending pairs and rebuild only that material's bounded reference
overlap search with the same coverage, material and moment gates.
No general recovery from invalid hashes or invalid map coverage is
allowed. Project only the seven fluid and six solid active components
of the missing oldest layer, preserving exact tagged traces and
signed reference integrals. Reconstruct the endpoint BDF2 rate from
actual accepted dt values. Independently compare the new solution to
a dense mass/mean KKT solve and require exact source-target trace
rates. Store an extra NPZ sidecar, cross-mass blocks and multipliers
plus a digest-bound JSON report; do not change native restart schema.

Four history-contract unit tests passed locally. Independent raw
HDF5 ownership replay, using the pinned ZIP and current isolated
intersection core, found 438 unchanged fluid blocks, three old solid
blocks outside the original entrywise geometry gate, and a rebuilt
solid map with 5094 candidates / 422 positive blocks. The rebuilt
solid first-moment error was 1.442e-11, below 2e-9. Dense independent
reference projection of the actual oldest layer gave:

| Domain | Fixed trace nodes | Reference integral relative error | Min target J |
| --- | ---: | ---: | ---: |
| Fluid | 50 | 1.762e-16 | 0.9999978032 |
| Solid | 80 | 9.452e-17 | 0.9999803602 |

All 32 common fluid-solid interface nodes matched in velocity and
displacement exactly. The endpoint fluid velocity and ALE velocity
derivatives matched the original source at all 50 fluid trace nodes
exactly. These local results are from independent dense projection
and isolated kernels, not the complete native-reader / sparse
production CI. The new archive workflow requires that integrated
gate, including independent dense KKT comparison.

    python -m tests.verify_bdf2_target_history_archive accepted.zip evidence/third-history

This is a reference transfer of the oldest layer only. It does not
claim current-configuration momentum projection of all three layers,
pressure correction, full FSI residual balance, or strict-current
continuation. No previously validated physical solve is repeated.
