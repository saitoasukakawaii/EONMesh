# MESH-47: RCR global histories

Opt-in EONSim export includes sorted tag/accepted port pressure pairs
(transfer_rcr_ports) and the native capacitor/current/previous/rate
array (rcr_capacitor). The reader validates finite sorted tags and exact
rank consensus. The neutral state retains both arrays in its source
receipt, and the target pack writes unchanged copies to all ranks.
Port pressure is independently stored in the solver reduced layout,
not inferred from interpolated nodal pressure. The target solver
checks physics identity, port ordering, and MPI consensus. No new
signature or RCR initialization is performed by Python.

The qualification runs a new six-step RCR elastic tube fixture with
BDF2 and generalized-alpha, same-mesh/native restart control and
refined 2-to-1 rank continuation. It checks circuit pressure and
capacitor balance/temporal update from CSV and rejects wrong tag and
inconsistent rank history. Initial scope fixed-time-step, stationary
single-port test, conforming nested Tet4. Multiport and moving ports
need their own numerical qualification. The adaptive-window driver
still excludes RCR pending separate integration tests.

## MESH-57A: physical multiport identity gate

Every explicitly exported RCR port tag must exist on a verified physical
fluid outlet of the source mesh and a verified exterior outlet of the
target partition before the native import package is published. Ordinary
pressure outlets without RCR are allowed. The port array is still ordered
by tag, and all three history values per port and the accepted reduced
port pressures are kept exactly; they are not reconstructed from nodal
values. Old checkpoints without optional transfer metadata remain
readable, but cannot enter the native transfer pack without it.

A new synthetic two-port transport regression checks exact rank consensus
and both source and target rejection of a missing physical tag. It uses
artificial checkpoints, not an EONSim solve. Actual multi-outlet circuit
continuation, combined packed+RCR solver qualification, and moving ports
are separate numerical acceptance gates.

## MESH-57B: physical two-port continuation qualification

The new dedicated workflow builds the pinned RCR-enabled EONSim and
uses an independently generated 960-Tet4 conforming T-junction with
two disjoint unit-area outlet caps (101, 102), one rectangular inlet,
and a solid shell. This is a manufactured stationary-port fixture,
not a physiological geometry. Both BDF2 and generalized-alpha use
distinct circuit parameters and accepted histories. Tests compare a
native same-mesh continuation with neutral same-mesh import, then
refine the interface and import from two ranks to one. A new ordinary
native restart controls the refined continuation. The target case
reverses model declaration order to check tag-stable solver identity.

For each port, the oracle independently reconstructs the RCR pressure
and capacitor balance, the time integration update, and checks the
pressure-face CSV against the reported circuit flow/load/power.
It checks exact history bytes in import HDF5 and reference-domain
conservation before the solver runs. Existing 2e-8 continuation and
circuit tolerance is retained. Only a successful workflow and archived
numerical evidence qualify this stage; the code or fixture alone is
not evidence of successful physical continuation. Packed partition
integration and moving ports remain separate acceptance gates.

## MESH-57C: joint packed partition and two-port FSI qualification

This separate test crosses the previously isolated packed and RCR
interfaces: real collective native packed preparation, a two-rank
accepted two-port checkpoint, nested refinement, four-rank packed
target import, and independent legacy target preparation at the same
rank count. Both BDF2 and generalized-alpha retain the existing circuit,
history, conservation and continuation acceptance tolerances. A native
restart after step four controls packed continuation; both physical
and global RCR states must agree with the respective controls.

The solver is a CI-local merge of exact candidate commits
34892727d4acf31a1beedc2efb77d50f860ecbe2 (packed state) and
9d3960dcbbed616fc708f361e07a897df8ea6190 (RCR transfer), with pinned
merge base 56784a78016ecd1b27328501049acc3e2790cb4e. CI fails on merge
conflicts, archives both parents and the combined tree/commit identity,
and never writes to EONSim-new. Qualification applies to that combined
candidate only, not to the solver main branch or future merges.
There is no claim of successful joint physical continuation before
the numerical evidence passes. Moving ports, adaptive time windows
and distributed field migration remain outside this gate.
