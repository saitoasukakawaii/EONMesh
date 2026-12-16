# MESH-58G1C: bounded pure-solid endpoint feasibility

This validation experiment lives in `tests/solid_endpoint_feasibility.py`.
Only the synthetic tests and the archived checkpoint audit use it.
Production restart correction remains the solver's responsibility.

The experiment uses the MESH-58G1B solid tangent with fixed history.
The caller must identify the actual unconstrained
pure-solid nodes using the coupled domain/constraint map. All other
displacement and velocity entries, including shared interface traces
and constrained caps, remain exactly fixed. Reference geometry and
accepted previous/older histories are immutable.

For BE or variable-step BDF2 let alpha be the endpoint derivative
coefficient and impose d_dot = v. The independent displacement and
velocity corrections initially satisfy

    alpha delta d - delta v = -(d_dot - v).

Project onto that affine relation by minimizing the squared
displacement- and velocity-scaled correction. The subsequent Newton
unknown is displacement on the supplied pure-solid free nodes only;
velocity is recomputed through the actual time map. The reduced
tangent on those nodes is

    K_reduced = K + alpha^2 M.

Use sparse direct solves and residual-decreasing backtracking. Reject
singular or nonfinite steps, invalid geometry, incompatible fixed
kinematics, excessive aggregate normalized endpoint correction,
iteration exhaustion, or final physical residual failure. An already
feasible endpoint is returned unchanged. The caller supplies positive
dimensional scales; the normalized L2 correction radius cannot exceed
0.1. Every result is independently reassembled in physical rows
before return.

Five synthetic tests cover both constitutive laws and both time maps,
nonzero exact fixed trace, input immutability, exact no-op, tight-radius
rejection, incompatible trace and invalid geometry/controls. SciPy
is required to run the experiment.

The existing SHA-256-pinned seven-checkpoint archive workflow adds a
manufactured perturbation/recovery audit, not a new physical solve:
each accepted state must first remain exactly unchanged; inject
deterministic normalized displacement and velocity perturbations of
1e-5 on pure-solid nodes, recover under a 0.005 radius, and compare
the physical residual with independent tetrahedral quadrature.
The independent momentum/kinematic limit is 2e-12 and normalized
recovery error limit is 1e-6. An insufficient radius must be rejected.
These are proposed acceptance gates until CI receipts are available.

No source/target momentum integral constraint is imposed here.
No historical-layer repair, shared-row or ALE equilibrium, external
wall support, actual transferred-candidate qualification, nonlinear
global feasibility guarantee, or native FSI restart is claimed.
