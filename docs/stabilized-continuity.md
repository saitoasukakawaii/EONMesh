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
