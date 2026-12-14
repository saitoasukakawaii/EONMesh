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

## MESH-58F1: fixed-geometry pressure-only projection

With geometry, velocity, velocity rate, ALE mesh velocity, density
and strictly positive cellwise tau frozen, the pressure equations
are affine in pressure. The correction solves

    A_p delta_p = -R(p),  q^T delta_p = 0
    (A_p)_ab = sum_e V_e tau_e grad(N_a) dot grad(N_b)
    q_a = sum_(e containing a) V_e/(4 sum_e V_e).

The connected positive-tau P1 stiffness block has one constant
null direction. Check the constant-test compatibility condition
(sum of the Galerkin rows, i.e. the signed net flux) before solving.
Its limit is atol + rtol times the L1 norm of the Galerkin rows.
Anchor the node with largest volume lump, solve the sparse principal
minor, and shift the correction to zero weighted mean. Do not project
or alter the RHS to conceal incompatibility. Independently recompute
all original pressure rows, including the anchor, with residual
limit atol + rtol times the largest final split term magnitude.
Defaults are atol=1e-12 in row units and rtol=1e-10. The gauge is
audited to a binary64 roundoff-scaled bound. No prescribed pressure
boundary conditions, disconnected domains, zero-tau cells, dynamic
tau, reduced RCR rows or velocity/geometry correction are supported.

Five isolated tests passed, including affine recovery, nonzero ALE
advection, dense KKT comparison, gauge and even permutation, and
explicit incompatible flux rejection. In local independent raw
HDF5 replay of the three accepted source generations of artifact
16716964797 (SHA-256 pinned by MESH-58D), the same helper perturbed
only the pressure in its original volume gauge and recovered:

| Step | Max initial row | Max final row | Max accepted pressure error | Max dense KKT difference |
| --- | ---: | ---: | ---: | ---: |
| BE 1 | 1.001376e-1 | 7.492176e-17 | 1.046038e-15 | 7.216450e-16 |
| BDF2 2 | 4.312916e-1 | 1.626981e-16 | 3.330669e-15 | 3.330669e-15 |
| BDF2 3 | 4.455505e-2 | 3.784950e-16 | 1.462719e-14 | 2.498002e-15 |

The independent dense oracle assembles element Gram blocks and gauge
lumps separately. All three deliberately incompatible velocity-flux
negative controls were rejected. The source-only workflow now requires
the same checks with the production native reader; full CI is pending.

    python -m tests.verify_stabilized_continuity_archive accepted.zip report.json --jacobian --pressure-projection

No physical solver was rerun. This recovery exercise does not qualify
target ALE pressure correction: the archived projected target contains
only two histories, not the older projected field needed for endpoint
BDF2. Do not invent a third history or treat this pressure-only solve
as a full momentum balance or strict-current continuation.
