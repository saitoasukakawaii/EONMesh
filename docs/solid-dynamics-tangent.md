# MESH-58G1B: reference solid dynamics tangent

This stage builds on MESH-58G1A. It adds analytic displacement and
acceleration partials of the uncondensed, reference Tet4 solid rows
for constant linear and compressible Neo-Hookean materials. The
reference mesh, material parameters and accepted histories remain fixed.
No external loads, ALE residual, interface slot mapping, or new restart
qualification is included.

For F = I + grad_X(d), J = det(F), Q = F^(-T), the derivative is

    delta P = mu delta F + lambda tr(F^(-1) delta F) Q
              + (mu - lambda log(J)) Q delta F^T Q.

Writing G_a for reference shape gradients and A_a = Q G_a:

    K[a,i,b,k] = V [mu delta_ik (G_a dot G_b)
                    + lambda A_ai A_bk
                    + (mu - lambda log(J)) A_ak A_bi]
    M[a,i,b,k] = rho V/20 (1 + delta_ab) delta_ik.

For the linear material use A = G and replace the final coefficient
by mu. The matrix-free action uses elementwise contractions and nodal
scatter, preserving exact rigid translation cancellation by subtracting
one local nodal direction. The independent CSR assembly uses batches of
2048 cells, node-major ordering and optional SciPy; it does not allocate
a dense global matrix. No scalability benchmark is claimed.

For fixed accepted histories, define alpha = 1/dt (BE) or
(1+2r)/(dt(1+r)) (BDF2, r = dt/previous_dt). The endpoint tangent is

    delta R_momentum = K delta d + alpha M delta v
    delta R_kinematic = alpha delta d - delta v.

The action uses the existing BDF rate map, with zero directions for the
accepted histories, and rejects invalid base histories and geometry.
This is a physical-space tangent, not a condensed shared FSI Jacobian.

Run:

    python -m unittest -v tests.test_solid_dynamics_tangent

Five isolated tests passed with NumPy 2.3.5 and SciPy 1.17.0:
centered differences at zero, finite and larger strain for both laws;
exact rigid translation and force balance; CSR/JVP equivalence, symmetry,
non-neighbor zero blocks and positive mass; BE/variable-step BDF2
endpoint differences; and invalid inputs. The local harness used the
exact solid_dynamics.py blob and the unchanged BDF helper definitions
from main (no full checkout or full suite). Integrated CI and the
authenticated archive tangent audit remain to be checked. No previously
accepted physical simulation has been rerun.
