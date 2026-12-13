# MESH-42: restartable transient FSI adaptation windows

Requires an actual accepted native v3 checkpoint created with the EONSim
neutral-transfer export flag, the exact source mesh and native partition,
the original self-contained fixed-step case, and matching executable.
The initial clock must precede every requested window. Example:

```bash
eonmesh adaptive-fsi mesh part-2 checkpoint --case case.json \
  --solver /opt/eonsim/bin/eonsim --mpiexec /usr/bin/mpiexec \
  --settings fsi-cycle.json -o campaign --max-windows 1
```

Repeat the identical command without the invocation limit to continue.
The case step budget never changes; stop_after controls window endpoints.
Every candidate and its native baseline begin at the SAME accepted
checkpoint, not the previous candidate endpoint. All geometry changes are
checked nested bisections, physical/history transfer is audited for
reference/current mass, momentum, kinetic and strain energy, target
native partitions are prepared by EONSim, and actual new-mesh state import
rebuilds reduced unknowns inside the solver. Compare endpoint clocks,
mass residuals, interface kinematics, positive Jacobians and checkpoint
versus VTU/PVTU native IDs, cells and active nodal fields before applying the strict multiobjective gate.
Reject failed or nonimproving candidates; the original-mesh continuation
becomes the accepted input when none passes. Accepted candidates are
ranked by total/interface indicator and cell count. This is a numerical
policy, not a certified error bound.

Each job has an input identity and immutable inventory receipt. A
completed baseline/candidate is read and verified again, not re-solved.
Failed candidates are terminal within the immutable plan; incomplete
attempts are moved to .incomplete before retry. Corrupted completed
artifacts stop the campaign. A manually recovered lock requires proof
no invocation remains active. --max-windows bounds newly processed
windows in one invocation, without changing the plan. Solver/launcher
hash and Python/runtime identity are checked; not a hermetic environment.
The final selection of every window has its own receipt.

Initial scope: conforming elastic Tet4, analytic circular inlet,
constant parameters and dt, ordinary ready BDF2/generalized-alpha or
BE, no RCR, external tables, event reset or reference projection. Native
rank-file partitions only; candidate prepare is serial. No automatic
distributed remeshing or packed checkpoint import here. No nonnested
remap, patient validation or automatic temporal-error estimate.

The archived replay workflow consumes exact prior run 49118446160 artifact
16678431528 (SHA-256 verified), without a solver build or invocation. It
checks both generalized-alpha and BDF2 accepted step logs/CSV histories,
rank-local VTU fields and native checkpoints before recomputing the candidate
gate. If the archive expires, this replay is unavailable, not a numerical
pass. The separate new two-window physical campaign qualifies execution.

A verified geometry identity is reserved before prepare/import/solve. A failed
candidate remains terminal for this plan and suppresses later identical
geometry, rather than repeating a known failed computation. Newly created
material-only midpoints carry canonical zero in inactive slots; their
active finite-element values and all old/shared values remain unchanged.
