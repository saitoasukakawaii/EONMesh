# MESH-58F2D: natural pressure and conforming reduced-row audit

Scope: EONSim-new commit
[1637f58](https://github.com/saitoasukakawaii/EONSim-new/commit/1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4)
and the original SHA-256-pinned artifact 16716964797. The conforming
elastic case has fixed inlet velocity, fixed inlet/outlet mesh caps,
fixed solid caps, constant natural pressure traction, no RCR,
no dynamic tau, grad-div or backflow. This is not a generic reduced
layout implementation for other boundary configurations.

## Native boundary semantics

In [fsi.cpp](https://github.com/saitoasukakawaii/EONSim-new/blob/1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4/src/physics/fsi.cpp#L170-L175)
the inlet adds the velocity and mesh constraints. The conforming
[reduced_layout.cpp](https://github.com/saitoasukakawaii/EONSim-new/blob/1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4/src/fem/reduced_layout.cpp#L112-L164)
retains every fluid pressure slot and aliases shared fluid/mesh
components to structural velocity. The mesh trace is a lifted slot,
not the structural velocity value. The independent representatives
are numbered in owned node-major physical order; ghost columns are
sorted by global reduced number. The natural pressure faces in
[fsi.cpp](https://github.com/saitoasukakawaii/EONSim-new/blob/1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4/src/physics/fsi.cpp#L327-L335)
apply an outward area-normal load to the **velocity** test rows in
[fsi_element.cpp](https://github.com/saitoasukakawaii/EONSim-new/blob/1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4/src/physics/fsi_element.cpp#L212-L248).
They do not prescribe nodal pressure. Do not add an artificial
Dirichlet pressure trace or assume the pressure-only constant mode
is a nullspace of the complete natural-traction FSI problem.

Local independent raw HDF5 replay of the 347 independent representatives
matched the archived reduced vectors element by element, including
ghost ordering, for all seven accepted generations:

| Archive | Accepted steps | Owned reduced sizes | Local stored sizes | Error |
| --- | --- | --- | --- | ---: |
| Source, 2 ranks | 1, 2, 3 | 218, 129 | 218, 243 | 0 |
| Target, 1 rank | 4, 5 | 347 | 347 | 0 |
| Target, 2 ranks | 4, 5 | 218, 129 | 218, 243 | 0 |

Fluid roles: 68 pressure nodes (17 on natural pressure faces), 25
fixed velocity nodes, 16 free shared structural master nodes,
27 pure-fluid free velocity nodes and 32 interface nodes overall.

## Independent momentum residual and constant mode

Reconstruct the affine P1 viscous, inertia/advection, weak pressure,
SUPG and natural traction terms from the pinned
[fluid_residual.hpp](https://github.com/saitoasukakawaii/EONSim-new/blob/1637f58ff35c7b3f6144c20dfb7bd0d5c556cdd4/include/eonsim/fluid_residual.hpp)
using explicit BE/BDF2 rates. Verify outward triangle orientation
against the cell topology. Only pure-fluid free velocity rows are
complete in this audit. A shared structural master additionally
requires solid and mesh contributions, so its fluid contribution
is reported separately, not accepted as the total row.

The analytic constant pressure momentum derivative is
minus the assembled cell volume times basis gradients. Verify it
by a unit pressure shift at fixed natural load. The pressure rows
are invariant, but the pure-fluid free momentum action has L2 norm
0.5527707983925666 on the target. A scalar least-squares shift on
these rows is a **diagnostic**, not a candidate modification.

Four isolated unit tests passed. Local raw-HDF5/source replay
reconstructed pure-fluid momentum row maxima of 2.442e-16,
2.821e-14 and 3.629e-13 on the three accepted source states.
The authenticated target reference and MESH-58F2C blockwise
candidate gave:

| Quantity | Reference | Joint candidate |
| --- | ---: | ---: |
| Pressure row max | 1.389062e-5 | 2.625396e-16 |
| Pure free momentum max | 2.143819e-5 | 2.886010e-5 |
| Pure free momentum L2 | 5.241799e-5 | 6.549646e-5 |
| Best constant shift | -9.584595e-7 | -4.803858e-6 |
| Momentum L2 after best shift | 5.241532e-5 | 6.544261e-5 |

The joint candidate still fails complete discrete momentum balance.
Pressure correction and integral constraints are not sufficient for
a qualified restart. The constant-mode diagnostic demonstrates that
this failure cannot be eliminated merely by choosing a different
pressure mean. No original accepted archive or candidate is changed.

The new workflow requires production history and native-reader
integration, independent dense reconstruction of the reference
oldest fluid field from the authenticated cross mass, the native
reduced ordering replay and source/target residual checks.
This gate records the unresolved target momentum residual instead
of accepting it as physical continuation. Full CI is pending.

    python -m tests.verify_reduced_pressure_archive accepted.zip evidence/reduced-pressure.json

No physical solver rerun, full shared momentum or solid/ALE residual
qualification, new native restart, or strict-current continuation
is claimed.
