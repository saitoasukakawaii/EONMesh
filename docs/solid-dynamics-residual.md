# MESH-58G1A: reference solid momentum and time-map audit

Independent of the pending fluid feasibility branch chain. Pinned
EONSim-new commit [1637f58](https://github.com/saitoasukakawaii/EONSim-new/commit/1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4).
The reference volume, consistent mass, and first Piola internal
force follow [solid_element.cpp](https://github.com/saitoasukakawaii/EONSim-new/blob/1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4/src/physics/solid_element.cpp).
For nodal displacement d, velocity v, acceleration a, and reference
basis gradient G_a:

    H = grad_X(d), F = I+H, J = det(F)
    P = mu F + (lambda log(J)-mu) F^(-T)
    R_a = V P G_a + rho V sum_b (1+delta_ab)/20 a_b.

For small H, evaluate J-1 from the trace, principal minors and
det(H), log(J) with log1p, and the stress using
F^(-T)[mu(H+H^T+H^T H)+lambda log(J) I]. This avoids cancellation
near the identity. The linear law also has an analytic test but
only compressible Neo-Hookean has archived qualification in this
stage. Nonpositive J is rejected for either law. No M94, wall
supports, generalized-alpha, or other external solid loads.

Use the existing genuine BE/variable-step BDF2 history map both
for solid acceleration and the displacement-rate minus velocity
kinematic residual. The independent oracle uses a difference
formula for BDF2, direct Piola stress and degree-two tetrahedron
quadrature for consistent inertia and kinetic energy. No solid
stress term is inferred from the fluid equations.

Five isolated unit tests passed, including affine stress and
consistent mass, rigid translation, tiny strain 1e-16, exact
variable-step quadratic kinematics and rejected inverted geometry.
Local raw HDF5 ownership/ghost replay verified SHA-256-pinned
artifact 16716964797. All seven accepted checkpoints used 288
solid Tet4 cells, 96 nodes, 48 fixed cap nodes, 32 pure free solid
nodes, and 16 free shared nodes. The original target reference
snapshot supplies actual step 3 and 2 history for continuation
step 4; step 5 uses actual step 4 history. No invented states.

| Accepted checkpoint | Pure solid free row maximum | Kinematics maximum |
| --- | ---: | ---: |
| Source BE 1 | 1.5753e-14 | 0 |
| Source BDF2 2 | 1.0337e-14 | 4.3368e-19 |
| Source BDF2 3 | 2.1004e-14 | 8.6736e-19 |
| Target rank-1 step 4 | 1.7110e-14 | 1.3010e-18 |
| Target rank-1 step 5 | 1.6293e-14 | 1.3010e-18 |
| Target rank-2 step 4 | 1.7110e-14 | 1.7347e-18 |
| Target rank-2 step 5 | 1.6298e-14 | 1.3010e-18 |

Independent complete physical solid row difference <=1.807e-14,
minimum J difference from archived solver CSV <=1.111e-15,
fixed solid cap values exactly zero. The shared solid contributions
are nonzero and require fluid and ALE terms before complete reduced
row acceptance. This checks new residual evidence on previously
accepted solves, not a repeated physical simulation.

    python -m tests.verify_solid_dynamics_archive accepted.zip evidence/solid-dynamics.json

Integrated CI must pass using the production native reader. No
solid material tangent, target candidate correction, ALE or shared
total equilibrium, native restart or new physical continuation
is qualified by this stage.
