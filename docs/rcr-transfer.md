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
