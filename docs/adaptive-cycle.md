# MESH-34: resumable scalar adaptive cycle

```bash
eonmesh adaptive-poisson mesh --solver /path/to/eonsim --settings cycle.json -o run
```

Example cycle.json:
```json
{"max_levels":3,"max_cells":100000,"eta_target":0.0,"theta":0.6,
 "refine":{"max_edges":50,"parts":4,"workers":4}}
```

The workflow is deliberately limited to the pinned solver's quadratic
manufactured Poisson problem. It executes solve, exact source matching,
boundary-value check, residual marking, and independently replayed
nested refinement. Each level is published atomically with file hashes,
source identity, solver executable identity, runtime and error/stop
receipts. Re-running the identical command reuses complete verified
levels without invoking the solver. The run plan is immutable; a changed
solver, source, environment or config requires a new directory.
A target, cell budget, level budget or absence of an eligible edge stops
the loop. The user must verify no invocation remains active before
manually removing a crash-left .active lock. Unfinished stages are not
accepted. This does not provide generalized-alpha/BDF2 restart transfer,
arbitrary FSI coupling, or a rigorous error bound.
