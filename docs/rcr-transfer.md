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
