# MESH-58G1B: archived endpoint tangent qualification

This follow-up extends the existing SHA-256-pinned MESH-58G1A native
checkpoint reader. It does not regenerate the source or continuation
simulations, change any accepted states, or introduce an external solver
dependency.

At every one of the seven accepted solid checkpoints, use three
deterministic directions: displacement only, velocity only, and mixed.
Fixed cap directions are zero. Compare the production history JVP and
CSR stiffness/mass actions with an independent complex-step derivative
of direct first Piola stress, degree-two tetrahedral mass quadrature,
and the difference-form BE/variable-step BDF2 endpoint rate.
The oracle does not call production residual or time-map helpers.

Both complex steps (1e-24 and 1e-20) must agree. Each of the internal,
inertia, momentum, displacement-rate, acceleration and kinematic
actions must agree with the oracle at a relative maximum-norm limit
of 5e-9, scaling summed terms by their constituent magnitudes.
Structurally zero directions must produce exactly zero actions.
The report includes per-direction errors, CSR nonzero counts,
time-map coefficient and cap-direction receipt. The existing
raw checkpoint provenance and residual acceptance gates are unchanged.

Two additional unit tests exercise an analytically known translation
and uniform inertia result and the full BE/BDF2 audit on a two-cell
synthetic mesh. The archived workflow includes both previous solid
test suites and the new independent oracle tests.

Qualification is conditional on successful CI and the seven archived
checkpoint receipts. These are solid endpoint tangents only: no
coupled shared-row/ALE tangent, corrected candidate, new native
restart, or production-scale performance qualification is claimed.

    python -m unittest -v tests.test_solid_dynamics_tangent_oracle
    python -m tests.verify_solid_dynamics_archive accepted.zip evidence/solid-dynamics.json
