# MESH-54: source-bound nonnested native FSI import

This pipeline connects existing native v3 read-only audit, nonnested P1
reference projection, optional MESH-53 current kinematics, and the native
import bridge. It never writes a native checkpoint signature or reduced
vector. Inputs are source and target Tet4 bundles, actual source native
partition and accepted checkpoint, and the actual target native partition.

Use explicit settings:
```json
{"native":{"scheme":"bdf2","rcr_count":0},"mode":"reference"}
```
`reference` supports the existing reference BE/BDF2/generalized-alpha
history contract. It does not certify current momentum or divergence.
`strict_current` is BE/BDF2 only, with optional `current` settings from
MESH-53; it enforces current momentum and selected discrete divergence.
It rejects an infeasible candidate; it never silently falls back to
reference mode. RCR and event-reset histories remain unsupported.

```bash
python -m eonmesh.nonnested_restart export source target source-part checkpoint target-part archive --settings transfer.json
python -m eonmesh.nonnested_restart verify source target source-part checkpoint target-part archive --settings transfer.json
mpiexec -n 2 eonsim -case target.json -partition target-part -fsi_import_state archive/import -checkpoint continued
```

The archive retains the audited source neutral snapshot, the reference
candidate and raw cross-mass evidence, optional corrected candidate and
multipliers, exact target rank HDF5 and hashes of every retained file.
Verification reopens the original native checkpoint, checks its actual
fields and solver-exported physics identity, replays reference and
optional current KKT constraints without another solve, and reconstructs
each import rank dataset and manifest without repacking. Rehashed
incorrect HDF5 fields are rejected. Publication is atomic.

The archive receipt explicitly sets physical_continuation_verified=false.
Only the actual solver, after checking its physics signature, prescribed
slots, reduced layout and advancing accepted steps, can qualify
continuation. The separate real-solver CI performs nonzero BDF2 on a
tube with interior nodes relocated independently in both domains,
preserving tagged material/exterior faces. It compares the resulting
one- and two-rank accepted histories. This is reference-mode
qualification, not strict current-mode physical continuation, nonlinear
strain-energy conservation, or arbitrary moving-interface remeshing.

## MESH-56B: packed nonnested replay integrity

The independent import replay reconstructs every rank dataset as before.
A shared packed partition is hashed twice during partition reconstruction
and once during the final distinct-file check, irrespective of target
rank count. Every rank still has its own exact array digest and HDF5
import data check. The final check covers the packed producer receipt
as well as partition bytes and rejects changes during replay; source
partition identities and manifest are rechecked before acceptance.
Legacy rank files are checked individually. No persisted digest cache
or skipped numerical projection checks are introduced.

A synthetic 1/3-rank packed-target regression measures hash invocations,
replays the nonnested import, and mutates the producer receipt after
partition reconstruction to demonstrate rejection. It is a transport
test, not proof of real packed nonnested solver continuation.

## MESH-58A: strict-current fixed-trace feasibility preflight

For a closed current fluid mesh with exactly prescribed exterior nodal
velocity, the net outward flux is fixed. For either cellwise P0 or
lumped-normalized weak P1 divergence constraints, the volume-weighted
mean of the dimensionless divergence rows equals L*Q/(U*V), where L is
the cube root of current volume, U the maximum source velocity component
(or one for zero velocity), and Q the outward volume flux. Its absolute
value lower-bounds the maximum divergence-row residual of any admissible
interior field. The independent exterior triangle integration uses a
cancellation-aware roundoff margin before rejection. No constraint
tolerance is relaxed.

`eonmesh.nonnested_restart.preflight(source, source_partition, checkpoint,
config)` accepts strict-current settings and returns source-bound JSON
compatible diagnostics for each accepted BE/BDF2 time level. A positive
compatibility result is necessary only, not proof of simultaneous
momentum/divergence feasibility, stabilization balance or native restart.
The strict export checks the same condition before reference projection;
the velocity projector also checks the actual target trace before current
cross-mass assembly. A rejected history raises FixedTraceFluxError with
the report and level, leaves no published archive, and never falls back
to reference mode. Successful archive receipt schema is unchanged.
Synthetic tests cover velocity-scale invariance, both divergence modes,
and rejection of only the previous BDF2 history before any projection.
Real stabilized FSI checkpoint qualification is a separate next gate.

## MESH-58B: archived real-state incompatibility audit

The dedicated audit reuses the actual successful BDF2 source checkpoint
and target reference projection from run 49212239065, artifact
16716964797 (SHA-256 b568d609d60839b56309a8107aa0558fc15fdab6ae74f2e043996f82497aad94).
It checks the source/target archives again without repeating their solver
calculation or reference projection solve. The independent oracle forms
the spatial Tet4 velocity gradients, pressure moments and current
momentum rows, eliminates the exact boundary trace, and solves the
linear-program minimax residual with separate primal/dual checks.
Passing the net-flux test is not sufficient. Both accepted history
levels and both divergence modes must be investigated. On this pinned
stabilized checkpoint the expected result is an incompatible strict
zero-divergence target; the production correction must reject with its
specific constraint failure. No fallback, altered tolerance or successful
strict-current continuation is claimed. This does not invalidate the
previously qualified reference-mode continuation.

The GitHub artifact currently expires on 2027-03-14; the exact downloaded
ZIP can also be retained independently and supplied to
`python -m tests.verify_strict_current_archive accepted.zip report.json`.
An unavailable or changed artifact is an explicit evidence failure, not
permission to substitute a new source or rerun a previously accepted case.

### Cross-runtime reference evidence replay

The replay performs all cross-mass, KKT, prescribed trace, state, hash
and configured physical acceptance checks before comparing saved
diagnostics. The comparison now recurses through numeric lists and
uses a narrowly scoped 256*machine-epsilon roundoff floor in the
natural units of cancellation-sensitive diagnostics: componentwise
absolute momentum integrals, divergence magnitude, energy/RMS changes,
dimensionless integral/volume errors and normalized mass-row residuals.
All other numeric fields retain the relative comparison, and structural
metadata remains exact. This is not a relaxation of the 1e-9 strict
divergence/momentum gate or the projection's own tolerances. A mismatch
reports its exact receipt path. Regression tests reject significant
changes and nonfinite values. No original checkpoint is modified.

### Reject inconsistent current constraints before intersection

The archived CI exposed a near-degenerate current Tet4 intersection
(Qhull precision error) before the solver could report incompatible
fixed-trace divergence and momentum. The strict reference projection
now assembles its actual normalized equality rows before current
cross-mass construction and checks a numerical left-nullspace witness
using SVD, without reusing the independent minimax LP. A separated
witness with checked stationarity rejects before intersection; an
inconclusive witness preserves the original cross-mass, coverage, Schur
and final constraint/KKT gates. The witness is floating-point evidence,
not an exact-predicate or exact-arithmetic certificate. The archive
requires the specific early rejection and compares its objective to
the independent endpoint LP optimum. This does not fix general
near-degenerate intersection geometry or certify feasible current
continuation. Neither the 1e-9 constraint tolerance nor the geometric
coverage tolerance is changed.

## MESH-58C: durable receipt and offline byte verification

The accepted MESH-58B CI (run 49221585464, job 151424213700) recorded
both independent LP and production SVD witnesses. The complete accepted
JSON report and both artifact identities are retained in
[`evidence/mesh-58b.json`](evidence/mesh-58b.json), linked to the
qualifying commit and its merge. The exact source and audit ZIPs remain
separate binary evidence and must be downloaded before their expiration.
Do not repack the ZIPs: their SHA-256 digests identify the downloaded
bytes, not simply the decompressed files.

```bash
gh api repos/saitoasukakawaii/EONMesh/actions/artifacts/16716964797/zip > mesh-58a-accepted-source.zip
gh api repos/saitoasukakawaii/EONMesh/actions/artifacts/16720513844/zip > mesh-58b-verified-audit.zip
python -m tests.verify_mesh58_evidence mesh-58a-accepted-source.zip mesh-58b-verified-audit.zip
```

Copy both byte-verified ZIPs to independent durable storage. The offline
checker needs only the Python standard library and the Git-tracked
receipt; it works after the original Actions artifacts expire, provided
the exact ZIPs were retained. The checker verifies identity, not a new
physical or numerical result. The separate original
`tests.verify_strict_current_archive` command still performs the
numerical audit on the source ZIP if an independent replay is needed.
No new physical solve or change in acceptance tolerance is required.
