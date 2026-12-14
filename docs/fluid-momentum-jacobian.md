# MESH-58F3A: analytic fluid momentum and pressure tangent

Derive the physical fluid tangent of the affine fixed-tau ALE residual
audited in MESH-58F2D (pinned EONSim-new 1637f58). The five independent
directions are current nodal coordinates, velocity, nodal pressure,
velocity rate and ALE mesh velocity. Fixed density, viscosity and
cellwise tau, convection on, zero grad-div and backflow, constant
natural traction, no RCR. The caller supplies the time-map chain rule.

With H=grad(delta x), dV=V tr(H) and dg=-g H. Differentiate the
viscous stress, nodal inertia/advection and consistent P1 test
moments, weak pressure, SUPG products and PSPG row. For the natural
traction on an outward triangle (a,b,c), differentiate its area
vector by

    d((b-a) cross (c-a)) =
        (db-da) cross (c-a) + (b-a) cross (dc-da).

The result exposes all five momentum contributions plus the complete
physical pressure action. The pressure action is independently
cross-checked against MESH-58E. Four frozen-geometry CSR partial
blocks (velocity, pressure, velocity rate, mesh velocity), each
with momentum and pressure test rows, use local analytic basis
seeding in 2048-cell batches, not global finite differences.
Geometry actions are matrix-free in this stage. This serial
reference assembly is not a production-scale performance claim.

Five isolated unit tests passed (Python 3.13, NumPy 2.3.5,
SciPy 1.17.0). The analytic split terms were checked by centered
differences on nonorthogonal tetrahedra, with nonzero natural
traction and the zero-tau limit, constant pressure action,
rigid translation and dilation, invalid directions, CSR action
equivalence and BE/variable-step BDF2 history chain. For step h
and previous step k, the independent coefficients of (current,
accepted, older) are (1/h+1/(h+k), -(h+k)/(hk), h/(k(h+k)).
The finite-difference side independently recomputes the real
history map. The BE limit uses (1/h,-1/h,0).

Local isolated replay of the SHA-256-pinned original artifact
16716964797 used raw native HDF5 history and the independently
reconstructed third reference layer, then generated the dual
measure candidate. Four cases, each 216 cells and 68 fluid
nodes, exercised all independent directions and the full
history chain at two centered step lengths (1e-4 and 5e-5).
Maximum relative errors of the combined test-space actions:

| Case | Momentum FD | Pressure FD | CSR max abs difference |
| --- | ---: | ---: | ---: |
| Source BE 1 | 1.585e-7 | 3.031e-7 | 5.552e-17 |
| Source BDF2 2 | 4.360e-8 | 7.951e-8 | 2.776e-16 |
| Source BDF2 3 | 8.032e-9 | 2.053e-8 | 4.164e-17 |
| Target dual | 2.426e-8 | 2.501e-8 | 4.164e-17 |

All split-term errors pass the 2e-6 relative plus binary64
roundoff-scaled finite-difference bound. Maximum independent
MESH-58E pressure-action difference is 8.327e-17. The archive
load is zero, while synthetic tests explicitly exercise nonzero
natural traction. The new integrated CI requires authenticated
production history/native reader and dual projection before the
same tangent checks; full repository CI is pending.

    python -m tests.verify_fluid_momentum_jacobian_archive accepted.zip evidence/fluid-momentum-jacobian.json

No candidate modification or physical solver rerun is performed.
This establishes a fixed-tau physical fluid tangent, not a
nonlinear correction, complete reduced FSI Jacobian, shared
structural row balance, solid/ALE tangent or restart acceptance.
